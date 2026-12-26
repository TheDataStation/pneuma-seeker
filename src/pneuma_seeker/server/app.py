import argparse
import asyncio
import contextlib
import logging
import secrets
import uuid

import uvicorn
from mcp.server.fastmcp import Context, FastMCP
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Mount, Route

from pneuma_seeker.config import Config
from pneuma_seeker.data.catalog import Catalog
from pneuma_seeker.data.workspace import Workspaces
from pneuma_seeker.discovery.index import Discovery
from pneuma_seeker.session.state import Session, Sessions
from pneuma_seeker.agents.base import make_agent
from pneuma_seeker.tools.conductor import ConductorTools, Materializer
from pneuma_seeker.tools.materializer import AgentMaterializer, MaterializerTools
from pneuma_seeker.web.api import Api, routes

CONDUCTOR, MATERIALIZER = "conductor", "materializer"

CONDUCTOR_INSTRUCTIONS = (
    "Pneuma-Seeker answers a question from data by reifying it as a relational object (T, S). T is the set of "
    "target views derived from the source tables. S is a short Python script over T that computes the answer. "
    "Before defining T and S, Pneuma-Seeker works out each information need: a fact about the data that the answer "
    "depends on. It probes the data to get evidence, and then states what it concludes (the reading). The steps "
    "are: find the tables (list_tables or discover_tables), set the information needs (set_information_needs), probe "
    "each information need (probe), "
    "state its reading (define_state with readings), define T and S (define_state), materialize (the Materializer "
    "builds the views of T, then S runs), and answer from S's result (answer). In SQL, write a table as "
    "<dataset>.\"<table>\"."
)


class PneumaSeekerServer:
    """Holds the catalog, workspaces, sessions and tools, and the chats' tokens."""

    def __init__(self, config: Config, materializer: Materializer | None = None) -> None:
        """Sets up the server; `materializer` fills T, by default a Materializer agent this server starts."""
        self.config = config
        self.catalog = Catalog(config)
        self.workspaces = Workspaces(config, self.catalog)
        self.sessions = Sessions(config.STATE_ROOT)
        self.discovery = Discovery(config, self.catalog, None)
        self.conductor = ConductorTools(config, self.catalog, self.workspaces, self.sessions, self.discovery,
                                        materializer or AgentMaterializer(self, make_agent(config)))
        self.materializer = MaterializerTools(config, self.workspaces, self.sessions, self.discovery)
        self.tokens: dict[str, tuple[str, str]] = {}  # Maps each token to (chat_id, role)

    def create_chat(self, datasets: list[str], question: str = "", chat_id: str | None = None) -> dict:
        """Creates a chat over `datasets`; returns its id and the Conductor's token. Raises ValueError."""
        unknown = [d for d in datasets if self.catalog.get(d) is None]
        if unknown or not datasets:
            raise ValueError(f"Unknown datasets: {', '.join(unknown)}" if unknown else "Give at least one dataset.")
        chat_id = chat_id or uuid.uuid4().hex[:12]
        self.sessions.create(chat_id, datasets, question)
        return {"chat_id": chat_id, "token": self.issue_token(chat_id, CONDUCTOR)}

    def issue_token(self, chat_id: str, role: str) -> str:
        token = secrets.token_urlsafe(24)
        self.tokens[token] = (chat_id, role)
        return token

    def revoke_token(self, token: str) -> None:
        self.tokens.pop(token, None)

    def end_chat(self, chat_id: str) -> None:
        self.tokens = {t: v for t, v in self.tokens.items() if v[0] != chat_id}
        self.sessions.remove(chat_id)
        self.workspaces.close(chat_id, delete=True)

    def session_for(self, token: str | None, role: str) -> Session | None:
        chat_id, token_role = self.tokens.get(token or "", (None, None))
        if chat_id is None or token_role != role:
            return None
        return self.sessions.get(chat_id)


def _token(ctx: Context) -> str | None:
    request = getattr(ctx.request_context, "request", None)
    header = request.headers.get("authorization", "") if request is not None else ""
    return header[7:].strip() if header.lower().startswith("bearer ") else None


def conductor_mcp(server: PneumaSeekerServer) -> FastMCP:
    """Builds the Conductor's MCP endpoint: each tool runs ConductorTools.call for the caller's chat."""
    mcp = FastMCP("Pneuma-Seeker", instructions=CONDUCTOR_INSTRUCTIONS, streamable_http_path="/")

    async def run(ctx: Context, tool: str, args: dict) -> str:
        session = server.session_for(_token(ctx), CONDUCTOR)
        if session is None:
            return "Not authorized: connect with this chat's Conductor token."
        ok, text = await asyncio.to_thread(server.conductor.call, session, tool, args)
        return text if ok else f"Refused: {text}"

    @mcp.tool(description='Lists the datasets this chat can use, with a description of each.')
    async def list_accessible_datasets(ctx: Context) -> str:
        return await run(ctx, "list_accessible_datasets", {})

    @mcp.tool(description='Lists all the tables of a small dataset, with their columns, column types and descriptions. For '
                          'a large dataset, use discover_tables instead.')
    async def list_tables(dataset: str, ctx: Context) -> str:
        return await run(ctx, "list_tables", {"dataset": dataset})

    @mcp.tool(description='Searches the named datasets for tables relevant to the query. Each dataset is searched '
                          'separately.')
    async def discover_tables(query: str, datasets: list[str], ctx: Context, k: int = 10) -> str:
        return await run(ctx, "discover_tables", {"query": query, "datasets": datasets, "k": k})

    @mcp.tool(description='Sets the list of information needs: the facts about the data that the answer depends on. To '
                          'change the list later, pass changes by number: {"2": "new text"} rewrites (or adds) information '
                          'need 2, and {"3": null} removes information need 3.')
    async def set_information_needs(needs: dict[str, str | None] | list[str], ctx: Context) -> str:
        return await run(ctx, "set_information_needs", {"needs": needs})

    @mcp.tool(description='Runs Python next to the data. sql(query) reads data with SQL and returns a pandas DataFrame; '
                          'it can only read, not write. pandas (pd), numpy (np) and scipy are available. The code must set `result`, which is recorded as '
                          'evidence for the given information need or needs.')
    async def probe(information_need: int | list[int], code: str, ctx: Context) -> str:
        return await run(ctx, "probe", {"information_need": information_need, "code": code})

    @mcp.tool(description='Records readings and defines T and S; one call can give any of them. readings: what you conclude '
                          'for each information need, for example {"2": "..."}. T: each view with its columns, {view: '
                          '[columns]}, together with column_descriptions, {view: {column: what it holds}}, '
                          'column_sources, {view: {column: ["<dataset>.<table>.<column>"]}}, and optionally '
                          'view_descriptions, {view: which rows it holds}. S: Python over the views of T, '
                          'which it gets as `tables`, {view: DataFrame}; it must set `result`. T and S are refused until '
                          'every information need has evidence and a reading.')
    async def define_state(ctx: Context, T: dict[str, list[str]] | None = None,
                           column_descriptions: dict[str, dict[str, str]] | None = None,
                           column_sources: dict[str, dict[str, list[str]]] | None = None,
                           view_descriptions: dict[str, str] | None = None,
                           S: str | None = None, readings: dict[str, str] | None = None) -> str:
        return await run(ctx, "define_state", {"T": T, "column_descriptions": column_descriptions,
                                               "column_sources": column_sources, "view_descriptions": view_descriptions,
                                               "S": S, "readings": readings})

    @mcp.tool(description='Has the Materializer build the views of T (only if T changed since the last time), then runs S '
                          'over them and shows the result.')
    async def materialize(ctx: Context) -> str:
        return await run(ctx, "materialize", {})

    @mcp.tool(description="Shows the next part of a reply that was too long to show at once. Use the output number and offset "
                          "given on the reply's last line.")
    async def read_result(output: int, ctx: Context, offset: int = 0) -> str:
        return await run(ctx, "read_result", {"output": output, "offset": offset})

    @mcp.tool(description="Gives the answer to the user. The answer must come from S's result.")
    async def answer(text: str, ctx: Context) -> str:
        return await run(ctx, "answer", {"text": text})

    return mcp


def materializer_mcp(server: PneumaSeekerServer) -> FastMCP:
    """Builds the Materializer's MCP endpoint: each tool runs MaterializerTools.call for the caller's chat."""
    mcp = FastMCP("Pneuma-Seeker Materializer", streamable_http_path="/",
                  instructions="Build the views of T in this chat's workspace from the source tables, using "
                               "run_python. When you are done, end with a short report as your last message.")

    async def run(ctx: Context, tool: str, args: dict) -> str:
        session = server.session_for(_token(ctx), MATERIALIZER)
        if session is None:
            return "Not authorized: connect with this chat's Materializer token."
        ok, text = await asyncio.to_thread(server.materializer.call, session, tool, args)
        return text if ok else f"Refused: {text}"

    @mcp.tool(description='Runs Python next to the data. sql(query) reads data with SQL and returns a pandas DataFrame; it '
                          'can only read, not write. To list a dataset\'s tables, use SHOW TABLES FROM <dataset>. save(df, "<view>") '
                          'saves a DataFrame as a view. pandas (pd), numpy (np) and scipy are available. Set `result` to '
                          'see a value or a table.')
    async def run_python(code: str, ctx: Context) -> str:
        return await run(ctx, "run_python", {"code": code})

    @mcp.tool(description="Shows the next part of a reply that was too long to show at once. Use the output number and offset "
                          "given on the reply's last line.")
    async def read_result(output: int, ctx: Context, offset: int = 0) -> str:
        return await run(ctx, "read_result", {"output": output, "offset": offset})

    return mcp


def build_app(server: PneumaSeekerServer) -> Starlette:
    """Builds the HTTP app: the chats' routes and the Conductor's and Materializer's MCP endpoints."""
    conductor = conductor_mcp(server)
    materializer = materializer_mcp(server)

    async def create(request: Request) -> JSONResponse:
        body = await request.json()
        try:
            chat = server.create_chat(body.get("datasets") or [], body.get("question", ""), body.get("chat_id"))
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        base = str(request.base_url).rstrip("/")
        return JSONResponse({**chat, "conductor_url": f"{base}/conductor/"})

    async def show(request: Request) -> JSONResponse:
        session = server.sessions.get(request.path_params["chat_id"])
        if session is None:
            return JSONResponse({"error": "no such chat"}, status_code=404)
        return JSONResponse(session.to_dict())

    async def end(request: Request) -> JSONResponse:
        server.end_chat(request.path_params["chat_id"])
        return JSONResponse({"ended": request.path_params["chat_id"]})

    @contextlib.asynccontextmanager
    async def lifespan(app):
        async with conductor.session_manager.run(), materializer.session_manager.run():
            yield
        server.workspaces.close_all()

    return Starlette(routes=[
        Route("/chats", create, methods=["POST"]),
        Route("/chats/{chat_id}", show, methods=["GET"]),
        Route("/chats/{chat_id}", end, methods=["DELETE"]),
        Mount("/conductor", app=conductor.streamable_http_app()),
        Mount("/materializer", app=materializer.streamable_http_app()),
        Mount("/api", routes=routes(Api(server))),
    ], lifespan=lifespan, middleware=[
        Middleware(CORSMiddleware, allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
                   allow_methods=["*"], allow_headers=["*"]),
    ])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=8770)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    uvicorn.run(build_app(PneumaSeekerServer(Config())), host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
