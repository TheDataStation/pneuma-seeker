import csv
import io
import json
import re
import shutil
import threading
import time
import zipfile
from pathlib import Path

from starlette.concurrency import iterate_in_threadpool, run_in_threadpool
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

from pneuma_seeker.data.catalog import NAME_RE, NAME_RULE
from pneuma_seeker.data.connectors import CONNECTOR_TYPES, build, quote_ident
from pneuma_seeker.web.chats import Chats, query_table, rows
from pneuma_seeker.web.users import Users

LABELS = {"csv_dir": "CSV files", "parquet_dir": "Parquet files", "duckdb": "DuckDB file", "sqlite": "SQLite file",
          "postgres": "PostgreSQL"}
UPLOAD_SUFFIXES = (".csv", ".tsv")
MAX_UPLOAD_BYTES = 500 * 1024 * 1024
CHAT_ID = re.compile(r"^[A-Za-z0-9-]{8,64}$")
BROWSE = "_browse"  # Names the workspace used to browse dataset tables outside any chat


class Problem(Exception):
    """Signals an error to return to the UI with its status."""

    def __init__(self, status: int, detail: str) -> None:
        super().__init__(detail)
        self.status, self.detail = status, detail


class Api:
    """Serves the chat UI: users, datasets and chats, under /api."""

    def __init__(self, server) -> None:
        self.server = server
        self.users = Users(server.config.STATE_ROOT)
        self.chats = Chats(server)
        self.uploads = server.config.STATE_ROOT / "uploads"
        self.indexing: dict[str, dict] = {}  # Tracks each dataset's index build

    # Authenticates requests and checks permissions.

    def user(self, request: Request) -> dict:
        header = request.headers.get("authorization", "")
        user = self.users.for_token(header.removeprefix("Bearer ").strip())
        if user is None:
            raise Problem(401, "Log in first.")
        return user

    def admin(self, request: Request) -> dict:
        user = self.user(request)
        if not user["is_admin"]:
            raise Problem(403, "Only an admin can do this.")
        return user

    def datasets_of(self, user: dict) -> list[str]:
        return [d for d in self.server.catalog.names() if self.users.can_use(user, d)]

    def chat(self, request: Request, user: dict):
        session = self.server.sessions.get(request.path_params["chat_id"])
        if session is None or session.user_id != user["user_id"]:
            raise Problem(404, "No such chat.")
        return session

    # Handles users.

    async def register(self, request: Request):
        body = await request.json()
        try:
            return self.users.register(body.get("email", ""), body.get("password", ""), body.get("username", ""))
        except ValueError as exc:
            raise Problem(400, str(exc))

    async def login(self, request: Request):
        body = await request.json()
        try:
            return self.users.login(body.get("email", ""), body.get("password", ""))
        except ValueError as exc:
            raise Problem(401, str(exc))

    async def logout(self, request: Request):
        self.users.logout(request.headers.get("authorization", "").removeprefix("Bearer ").strip())
        return {"status": "ok"}

    async def me(self, request: Request):
        user = self.user(request)
        if request.method == "PATCH":
            body = await request.json()
            return self.users.update(user["user_id"], {"username": body.get("username")})
        return Users.public(user)

    async def change_password(self, request: Request):
        user, body = self.user(request), await request.json()
        try:
            self.users.change_password(user["user_id"], body.get("current_password", ""), body.get("new_password", ""))
        except ValueError as exc:
            raise Problem(400, str(exc))
        return {"status": "ok"}

    async def list_users(self, request: Request):
        self.admin(request)
        return [Users.public(u) for u in self.users.all()]

    async def one_user(self, request: Request):
        admin, user_id = self.admin(request), request.path_params["user_id"]
        if self.users.get(user_id) is None:
            raise Problem(404, "No such user.")
        if request.method == "DELETE":
            if user_id == admin["user_id"]:
                raise Problem(400, "You cannot delete your own account.")
            self.users.delete(user_id)
            return {"status": "ok", "message": "User deleted."}
        if request.method == "PATCH":
            return self.users.update(user_id, await request.json())
        return Users.public(self.users.get(user_id))

    # Handles datasets.

    def dataset_info(self, name: str) -> dict:
        source = self.server.catalog.get(name)
        path = Path(source["config"].get("path", "/")).resolve()
        local = source["type"] == "csv_dir" and self.uploads.resolve() in path.parents
        return {"name": name, "connector_type": source["type"], "connector_label": LABELS.get(source["type"], source["type"]),
                "is_local": local}

    async def list_datasets(self, request: Request):
        user = self.user(request)
        return {"datasets": [self.dataset_info(d) for d in self.datasets_of(user)], "can_manage": user["is_admin"]}

    async def upload_limits(self, request: Request):
        self.user(request)
        return {"max_file_bytes": MAX_UPLOAD_BYTES, "accepted": list(UPLOAD_SUFFIXES)}

    async def upload(self, request: Request):
        self.admin(request)
        name, filename = request.path_params["name"], Path(request.path_params["filename"]).name
        create = request.query_params.get("create") == "true"
        replace = request.query_params.get("replace") == "true"
        if Path(filename).suffix.lower() not in UPLOAD_SUFFIXES:
            raise Problem(400, f"Upload {' or '.join(UPLOAD_SUFFIXES)} files.")
        existing = self.server.catalog.get(name)
        if existing is None and not create:
            raise Problem(404, "No such dataset.")
        if existing is not None and not self.dataset_info(name)["is_local"]:
            raise Problem(400, "Files can only be added to uploaded datasets.")
        if existing is None and not NAME_RE.match(name):
            raise Problem(400, f"Name the dataset with {NAME_RULE}.")
        folder = self.uploads / name
        target = folder / filename
        if target.exists() and not replace:
            raise Problem(409, f"{filename} is already in {name}.")
        folder.mkdir(parents=True, exist_ok=True)
        size = 0
        with target.open("wb") as out:
            async for chunk in request.stream():
                size += len(chunk)
                if size > MAX_UPLOAD_BYTES:
                    out.close()
                    target.unlink(missing_ok=True)
                    raise Problem(413, "The file is too large.")
                out.write(chunk)
        if existing is None:
            self.server.catalog.register(name, "csv_dir", {"path": str(folder)})
        self.start_index(name)
        table = Path(filename).stem
        return {"dataset_name": name, "created_dataset": existing is None,
                "tables": [{"name": table, "rows": 0, "columns": 0, "replaced": replace}]}

    async def delete_table(self, request: Request):
        self.admin(request)
        name, table = request.path_params["name"], request.path_params["table"]
        if self.server.catalog.get(name) is None or not self.dataset_info(name)["is_local"]:
            raise Problem(400, "Tables can only be deleted from uploaded datasets.")
        for suffix in UPLOAD_SUFFIXES:
            (self.uploads / name / f"{table}{suffix}").unlink(missing_ok=True)
        self.start_index(name)
        return Response(status_code=204)

    async def remove_dataset(self, request: Request):
        self.admin(request)
        name = request.path_params["name"]
        local = self.server.catalog.get(name) is not None and self.dataset_info(name)["is_local"]
        self.server.catalog.remove(name)
        if local:
            shutil.rmtree(self.uploads / name, ignore_errors=True)
        return Response(status_code=204)

    async def source(self, request: Request):
        self.admin(request)
        name = request.path_params["name"]
        if self.server.catalog.get(name) is None:
            raise Problem(404, "No such dataset.")
        connector = self.server.catalog.connector(name)
        ok, error, count = await run_in_threadpool(connector.health_check)
        return {**self.dataset_info(name), "config": connector.redacted_config(),
                "health": {"ok": ok, "error": error, "table_count": count}}

    async def test_source(self, request: Request):
        self.admin(request)
        body = await request.json()
        try:
            connector = build(body.get("connector_type", ""), body.get("config") or {})
        except ValueError as exc:
            raise Problem(400, str(exc))
        ok, error, count = await run_in_threadpool(connector.health_check)
        return {"ok": ok, "error": error, "table_count": count}

    async def add_source(self, request: Request):
        self.admin(request)
        body = await request.json()
        name, kind = body.get("name", ""), body.get("connector_type", "")
        if self.server.catalog.get(name) is not None:
            raise Problem(409, f"A dataset named {name} already exists.")
        if kind not in CONNECTOR_TYPES:
            raise Problem(400, f"Unknown connector type {kind!r}.")
        try:
            self.server.catalog.register(name, kind, body.get("config") or {})
        except ValueError as exc:
            raise Problem(400, str(exc))
        self.start_index(name)
        return self.dataset_info(name)

    async def update_source(self, request: Request):
        self.admin(request)
        name, body = request.path_params["name"], await request.json()
        source = self.server.catalog.get(name)
        if source is None:
            raise Problem(404, "No such dataset.")
        config = {**source["config"], **{k: v for k, v in (body.get("config") or {}).items() if v != "••••••••"}}
        try:
            self.server.catalog.register(name, source["type"], config)
        except ValueError as exc:
            raise Problem(400, str(exc))
        self.start_index(name)
        return self.dataset_info(name)

    def start_index(self, name: str) -> None:
        """Builds a dataset's discovery index and data pitfalls in the background."""
        if self.indexing.get(name, {}).get("state") == "building":
            return
        status = self.indexing[name] = {"state": "building", "built_at": None, "error": None, "progress": None}

        def work() -> None:
            try:
                self.server.discovery.rebuild(name, lambda done, total: status.update(progress={"done": done, "total": total}))
                self.server.conductor.pitfalls.build(name, force=True)
                status.update(state="built", built_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), progress=None)
            except Exception as exc:
                status.update(state="failed", error=str(exc)[:500])

        threading.Thread(target=work, daemon=True).start()

    async def index(self, request: Request):
        user, name = self.user(request), request.path_params["name"]
        if request.method == "POST":
            self.admin(request)
            self.start_index(name)
            return {"started": True}
        if not self.users.can_use(user, name) or self.server.catalog.get(name) is None:
            raise Problem(404, "No such dataset.")
        status = self.indexing.get(name)
        if status is None:
            state = self.server.discovery.status(name)
            status = {"state": "built" if state == "current" else "missing", "built_at": None, "error": None,
                      "progress": None}
        return {"dataset_name": name, "method": "m1", **status}

    async def description(self, request: Request):
        user, name = self.user(request), request.path_params["name"]
        if not self.users.can_use(user, name) or self.server.catalog.get(name) is None:
            raise Problem(404, "No such dataset.")
        descriptions = self.server.catalog.descriptions(name)
        if request.method == "PUT":
            self.admin(request)
            descriptions["dataset"] = ((await request.json()).get("description") or "").strip()
            self.server.catalog.set_descriptions(name, descriptions)
        return {"dataset_name": name, "description": descriptions.get("dataset") or ""}

    def browse(self, user: dict, name: str):
        if not self.users.can_use(user, name) or self.server.catalog.get(name) is None:
            raise Problem(404, "No such dataset.")
        workspace = self.server.workspaces.get(BROWSE)
        workspace.attach(name)
        return workspace

    async def dataset_tables(self, request: Request):
        user, name = self.user(request), request.path_params["name"]
        self.browse(user, name)
        return {"tables": self.server.catalog.table_names(name)}

    async def dataset_table_query(self, request: Request):
        user, name, q = self.user(request), request.path_params["name"], request.query_params
        workspace = self.browse(user, name)
        relation = f"{name}.{quote_ident(q.get('table_id', ''))}"
        return await run_in_threadpool(query_table, workspace, relation, int(q.get("limit", 50)),
                                       int(q.get("offset", 0)), q.get("order_by"), q.get("order_dir", "asc"),
                                       q.get("search"))

    # Handles chats.

    async def chat_datasets(self, request: Request):
        return {"datasets": self.datasets_of(self.user(request)), "multi_dataset_enabled": True}

    async def send(self, request: Request):
        user, body = self.user(request), await request.json()
        message = (body.get("message") or "").strip()
        if not message:
            raise Problem(400, "The message is empty.")
        chat_id = body.get("chat_id") or ""
        if not CHAT_ID.match(chat_id):
            raise Problem(400, "Give the chat an id (letters, digits and dashes).")
        session = self.server.sessions.get(chat_id)
        if session is not None and session.user_id != user["user_id"]:
            raise Problem(404, "No such chat.")
        if session is None:
            allowed = self.datasets_of(user)
            chosen = body.get("dataset_name")
            datasets = [chosen] if chosen and not body.get("multi_dataset") and chosen in allowed else allowed
            if not datasets:
                raise Problem(400, "You have no datasets to ask about yet.")
            session = self.chats.start(user, datasets, chat_id)

        async def stream():
            async for event in iterate_in_threadpool(self.chats.turn(session, message)):
                yield json.dumps(event) + "\n"

        return StreamingResponse(stream(), media_type="application/x-ndjson",
                                 headers={"X-Chat-Id": session.chat_id})

    async def sessions(self, request: Request):
        user, q = self.user(request), request.query_params
        limit, offset, query = int(q.get("limit", 10)), int(q.get("offset", 0)), (q.get("query") or "").lower()
        chats = [c for c in self.server.sessions.of_user(user["user_id"]) if query in c["title"].lower()]
        page = chats[offset:offset + limit]
        return {"chats": [{"id": c["id"], "title": c["title"],
                           "lastActive": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(c["updated_at"]))} for c in page],
                "has_more": offset + limit < len(chats), "next_offset": offset + limit if offset + limit < len(chats) else None}

    async def history(self, request: Request):
        user = self.user(request)
        session = self.chat(request, user)
        return {"user_id": user["user_id"], "chat_id": session.chat_id, "messages": session.messages,
                "dataset_name": session.datasets[0] if len(session.datasets) == 1 else None}

    async def delete_chat(self, request: Request):
        session = self.chat(request, self.user(request))
        self.server.workspaces.close(session.chat_id, delete=True)
        self.server.sessions.delete(session.chat_id)
        return {"detail": "Chat deleted."}

    async def state(self, request: Request):
        return await run_in_threadpool(self.chats.state, self.chat(request, self.user(request)))

    async def result(self, request: Request):
        return await run_in_threadpool(self.chats.result_rows, self.chat(request, self.user(request)))

    async def table_query(self, request: Request):
        session, q = self.chat(request, self.user(request)), request.query_params
        try:
            relation = self.chats.relation(session, q.get("table_id", ""), q.get("dataset_name"))
        except KeyError:
            raise Problem(404, "No such table.")
        workspace = self.server.workspaces.get(session.chat_id)
        return await run_in_threadpool(query_table, workspace, relation, int(q.get("limit", 50)),
                                       int(q.get("offset", 0)), q.get("order_by"), q.get("order_dir", "asc"),
                                       q.get("search"))

    def table_csv(self, session, table: str, dataset: str | None = None) -> str:
        workspace = self.server.workspaces.get(session.chat_id)
        frame = workspace.execute(f"SELECT * FROM {self.chats.relation(session, table, dataset)}")
        out = io.StringIO()
        writer = csv.DictWriter(out, fieldnames=list(frame.columns))
        writer.writeheader()
        writer.writerows(rows(frame))
        return out.getvalue()

    async def table_download(self, request: Request):
        session, q = self.chat(request, self.user(request)), request.query_params
        table = q.get("table_id", "")
        try:
            text = await run_in_threadpool(self.table_csv, session, table, q.get("dataset_name"))
        except KeyError:
            raise Problem(404, "No such table.")
        return Response(text, media_type="text/csv", headers={"Content-Disposition": f'attachment; filename="{table}.csv"'})

    async def target_views(self, request: Request):
        session = self.chat(request, self.user(request))
        if not session.materialized():
            raise Problem(400, "T is not built yet.")
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
            for table in session.T:
                archive.writestr(f"{table}.csv", await run_in_threadpool(self.table_csv, session, table))
        return Response(buffer.getvalue(), media_type="application/zip",
                        headers={"Content-Disposition": 'attachment; filename="target_views.zip"'})


def handle(method):
    """Wraps a handler: returns its result as JSON, and a Problem as its status and detail."""
    async def endpoint(request: Request):
        try:
            result = await method(request)
        except Problem as problem:
            return JSONResponse({"detail": problem.detail}, status_code=problem.status)
        return result if isinstance(result, Response) else JSONResponse(result)
    return endpoint


def routes(api: Api) -> list[Route]:
    """Returns the UI's routes, to mount under /api."""
    table = [
        ("/auth/register", api.register, ["POST"]), ("/auth/login", api.login, ["POST"]),
        ("/auth/logout", api.logout, ["POST"]), ("/auth/me", api.me, ["GET", "PATCH"]),
        ("/auth/me/change-password", api.change_password, ["POST"]), ("/auth/users", api.list_users, ["GET"]),
        ("/auth/users/{user_id}", api.one_user, ["GET", "PATCH", "DELETE"]),
        ("/datasets", api.list_datasets, ["GET"]), ("/datasets/uploads/limits", api.upload_limits, ["GET"]),
        ("/datasets/sources/test", api.test_source, ["POST"]), ("/datasets/sources", api.add_source, ["POST"]),
        ("/datasets/sources/{name}", api.update_source, ["PUT"]),
        ("/datasets/{name}/upload/{filename}", api.upload, ["PUT"]),
        ("/datasets/{name}/tables/{table}", api.delete_table, ["DELETE"]),
        ("/datasets/{name}/source", api.source, ["GET"]), ("/datasets/{name}/index", api.index, ["GET", "POST"]),
        ("/datasets/{name}/description", api.description, ["GET", "PUT"]),
        ("/datasets/{name}/tables", api.dataset_tables, ["GET"]),
        ("/datasets/{name}/query", api.dataset_table_query, ["GET"]),
        ("/datasets/{name}", api.remove_dataset, ["DELETE"]),
        ("/chat/datasets", api.chat_datasets, ["GET"]), ("/chat/", api.send, ["POST"]),
        ("/chat/sessions", api.sessions, ["GET"]), ("/chat/{chat_id}/history", api.history, ["GET"]),
        ("/chat/{chat_id}/state", api.state, ["GET"]), ("/chat/{chat_id}/result", api.result, ["GET"]),
        ("/chat/{chat_id}/table", api.table_query, ["GET"]),
        ("/chat/{chat_id}/table/download", api.table_download, ["GET"]),
        ("/chat/{chat_id}/target_views", api.target_views, ["GET"]),
        ("/chat/{chat_id}", api.delete_chat, ["DELETE"]),
    ]
    return [Route(path, handle(method), methods=methods) for path, method, methods in table]
