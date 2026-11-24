import re
from logging import Logger
from time import time
from typing import Any, Callable

from pandas import DataFrame
from tiktoken import encoding_for_model

from pneuma_seeker.provenance.graph import ProvenanceGraph
from pneuma_seeker.services.core.action_set.main import ActionSet
from pneuma_seeker.services.core.api.db import DBAPI
from pneuma_seeker.services.core.api.language_model import LanguageModelAPI
from pneuma_seeker.services.core.conductor.models import (
    ConductorResponse,
    ConductorResponseType,
)
from pneuma_seeker.services.core.conductor.prompt_factory import ConductorPromptFactory
from pneuma_seeker.services.core.conductor.state import ConductorState
from pneuma_seeker.services.core.ir_system.tribal_knowledge import TribalKnowledgeRetriever
from pneuma_seeker.services.core.dataset_context import (
    MULTI_DATASET_MODE,
    DatasetContext,
    dataset_of,
    in_scope,
    merge_retrieved,
    table_key,
)
from pneuma_seeker.services.core.retrieved_tables import source_tables
from pneuma_seeker.services.core.materializer.main import (
    MaterializationIncomplete,
    Materializer,
)
from pneuma_seeker.services.core.materializer.models import MaterializerMode
from pneuma_seeker.shared.config import Config
from pneuma_seeker.shared.logger import format_timing, formatted_log
from pneuma_seeker.shared.parser import parse_json
from pneuma_seeker.shared.str_processor import dataframe_to_preview_str
from pneuma_seeker.shared.schemas.core.action import ActionExecutionStatus, ActionNames
from pneuma_seeker.shared.schemas.core.ir_system import (
    AbstractDocument,
    RetrieverType,
    Table,
    convert_retrieval_results_to_str,
)
from pneuma_seeker.shared.schemas.language_model.message import LLMMessage
from pneuma_seeker.shared.schemas.language_model.option import LLMOption
from pneuma_seeker.shared.schemas.language_model.role import Role

# Times a turn an empty or all-NULL result of a new S is handed back before being accepted.
MAX_DEGENERATE_HANDBACKS = 3


def split_information_needs(needs: str) -> list[str]:
    """
    Splits the planned numbered list of information needs into one string per need
    (continuation lines stay with their need). Unnumbered text is one need.
    """
    items: list[str] = []
    for line in needs.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if re.match(r"^\d+[.)]\s+", stripped):
            items.append(re.sub(r"^\d+[.)]\s+", "", stripped))
        elif items:
            items[-1] += " " + stripped
        else:
            items.append(stripped)
    return [" ".join(item.split()) for item in items if item.strip()]

class Conductor:
    def __init__(
        self,
        user_id: str,
        chat_id: str,
        config: Config,
        logger: Logger,
        prov_graph: ProvenanceGraph,
        db_api: DBAPI,
        language_model_api: LanguageModelAPI,
        frontend_callback: Callable[[ConductorResponse], None],
    ) -> None:
        self.user_id = user_id
        self.chat_id = chat_id
        self.config = config
        self.logger = logger
        self.prov_graph = prov_graph
        self.db_api = db_api
        self.language_model_api = language_model_api
        self.frontend_callback = frontend_callback

        self.action_set = ActionSet(
            self.user_id,
            self.chat_id,
            self.config,
            self.logger,
            self.prov_graph,
            self.db_api,
            self.language_model_api,
        )
        self.prompt_factory = ConductorPromptFactory(self.config, self.action_set)
        self.tribal_knowledge_retriever = TribalKnowledgeRetriever(
            self.config, self.logger, self.db_api, self.language_model_api
        )
        self.materializer = Materializer(
            self.user_id,
            self.chat_id,
            self.config,
            self.logger,
            self.prov_graph,
            self.action_set,
            self.db_api,
            self.language_model_api,
            log_callback=lambda msg: self.frontend_callback(
                ConductorResponse(ConductorResponseType.LOG, msg)
            ),
        )

        self.state = ConductorState()
        self.retrieved_tables: list[AbstractDocument] = []
        self.external_tables: list[AbstractDocument] = []
        self.enumerated_tables: list[AbstractDocument] = []
        self.web_search_result: AbstractDocument | None = None
        self.web_crawl_result: AbstractDocument | None = None
        self.join_paths: str | None = None
        self.used_memory_entries: list[dict[str, Any]] = []
        self.dataset_ctx = DatasetContext.single("")
        self._memory_group_ids: list[str] = []
        self._memory_datasets_seen: set[str] = set()
        self._tribal_knowledge_queries: list[str] = []
        self.found_by: dict[str, list[str]] = {}  # "<dataset>.<table>" -> queries that found it
        self.latest_retrieval: set[str] = set()
        self._needs: list[str] = []
        self._need_resolutions: dict[int, str] = {}

        self.user_facing_response = ""
        self.actions: list[str] = []
        self.llm_messages: list[LLMMessage] = []
        self.interaction_history: list[LLMMessage] = []

        self._pending_plan_feedback: str | None = None
        self._plan_mode: bool = False
        # Scripts (S) whose empty or all-NULL result was handed back this turn.
        self._degenerate_scripts: set[str] = set()
        self._information_needs: str | None = None

        self._action_handlers: dict[str, Any] = {
            ActionNames.SITUATIONAL_ANALYSIS.value: self._handle_situational_analysis,
            ActionNames.USER_FACING_COMMUNICATION.value: self._handle_user_facing_communication,
            ActionNames.TABLE_RETRIEVE.value: self._handle_table_retrieve,
            ActionNames.WEB_SEARCH.value: self._handle_web_search,
            ActionNames.WEB_CRAWL.value: self._handle_web_crawl,
            ActionNames.TABLE_ENUMERATION.value: self._handle_table_enumeration,
            ActionNames.DATASET_LISTING.value: self._handle_dataset_listing,
            ActionNames.STATE_MANIPULATION.value: self._handle_state_manipulation,
            ActionNames.MATERIALIZER.value: self._handle_materializer,
            ActionNames.PYTHON_EXECUTOR.value: self._handle_python_executor,
            ActionNames.CONTEXT_EXTRACTION.value: self._handle_context_extraction,
        }

    def chat(
        self,
        user_message: str,
        interaction_history: list[LLMMessage],
        external_table_paths: list[str],  # TODO: handle reading external tables
        plan_mode: bool = False,
        dataset_name: str = "",
        memory_group_ids: list[str] | None = None,
        multi_dataset: bool = False,
        accessible_datasets: list[str] | None = None,
    ):
        """Processes user message and yields responses.

        With `multi_dataset` (and Config.ENABLE_MULTI_DATASET), tables may be
        retrieved from any of `accessible_datasets`; `dataset_name` is then only
        the default. Otherwise every retrieval targets `dataset_name`.
        """
        self._log(f"Processing user message: {user_message}")

        chat_start_time = time()
        self._reset_conductor()
        self._plan_mode = plan_mode and self.config.ENABLE_PLAN_MODE
        self.interaction_history = interaction_history
        if multi_dataset and self.config.ENABLE_MULTI_DATASET:
            self.dataset_ctx = DatasetContext(
                default=dataset_name,
                accessible=tuple(accessible_datasets or ([dataset_name] if dataset_name else [])),
                multi=True,
            )
            self._log(f"Multi-dataset mode: {self.dataset_ctx.describe()}")
        else:
            self.dataset_ctx = DatasetContext.single(dataset_name)
        self.action_set.registry.set_active_modes(
            {MULTI_DATASET_MODE} if self.dataset_ctx.multi else set()
        )
        # The workspace connection is cached per chat, so datasets attached in an
        # earlier (multi-dataset) turn would otherwise stay queryable by raw SQL.
        try:
            detached = self.db_api.detach_datasets_except(
                self.user_id, self.chat_id, set(self.dataset_ctx.accessible)
            )
            if detached:
                self._log(f"Detached datasets outside this turn's scope: {detached}")
        except Exception as exc:
            self._log(f"Could not restrict attached datasets: {exc}")
        # Likewise drop tables (carried over from earlier turns or restored with
        # the session) whose dataset is outside this turn's scope. Only possible
        # after a multi-dataset turn or a change in access; a no-op otherwise.
        if self.dataset_ctx.multi or dataset_name:
            for attr in ("retrieved_tables", "enumerated_tables"):
                tables = getattr(self, attr)
                kept = in_scope(tables, self.dataset_ctx.accessible)
                if len(kept) != len(tables):
                    self._log(
                        f"Dropped {len(tables) - len(kept)} {attr.replace('_', ' ')} "
                        "from datasets outside this turn's scope."
                    )
                    setattr(self, attr, kept)
                    if attr == "retrieved_tables":
                        try:
                            self.join_paths = self.action_set.discover_join_paths(kept)
                        except Exception as exc:
                            self._log(f"=> Error during join path extraction: {exc}")
        self._memory_group_ids = memory_group_ids or []
        self._memory_datasets_seen = {dataset_name}
        self.used_memory_entries = []

        self.llm_messages = [
            LLMMessage(
                role=Role.SYSTEM.value,
                content=(
                    self.prompt_factory.get_plan_mode_sys_prompt()
                    if self._plan_mode
                    else self.prompt_factory.get_sys_prompt()
                ),
            )
        ]
        self._plan_information_needs(user_message, dataset_name)
        # Tribal knowledge is retrieved per planned need (or for the user's message).
        self._needs = split_information_needs(self._information_needs or "")
        self._tribal_knowledge_queries = self._needs or [user_message]
        self.used_memory_entries = self._fetch_tribal_knowledge(dataset_name)
        if self.used_memory_entries:
            self.llm_messages.append(
                LLMMessage(
                    role=Role.SYSTEM.value,
                    content=self.prompt_factory.get_tribal_knowledge_prompt(
                        self.used_memory_entries
                    ),
                )
            )
        current_step = 0
        prev_accumulated_in_tokens = self.language_model_api.llm.total_input_tokens
        prev_accumulated_out_tokens = self.language_model_api.llm.total_output_tokens
        prev_accumulated_llm_time = self.language_model_api.llm.total_llm_time
        prev_accumulated_cached_tokens = self.language_model_api.llm.total_cached_input_tokens

        while (
            self.user_facing_response == ""
            and current_step < self.config.MAX_CONDUCTOR_STEPS
        ):
            step_start_time = time()
            current_step += 1

            message = f"[Step {current_step} / up to {self.config.MAX_CONDUCTOR_STEPS}] Planning actions..."
            self.frontend_callback(
                ConductorResponse(ConductorResponseType.LOG, message)
            )
            self._log(message)

            curr_state_msg = LLMMessage(
                role=Role.USER.value,
                content=self.prompt_factory.get_curr_state_prompt(
                    current_step,
                    self.state,
                    interaction_history,
                    self.actions,
                    self.retrieved_tables,
                    user_message,
                    self.enumerated_tables,
                    self.external_tables,
                    self.web_search_result,
                    self.web_crawl_result,
                    self.join_paths,
                    information_needs=self._needs,
                    need_resolutions=self._need_resolutions,
                    spotlight=self._spotlight(),
                    found_by=self.found_by,
                    dataset_scope=self.dataset_ctx.describe(),
                ),
            )

            try:
                llm_response = "".join(
                    self.language_model_api.chat(
                        self.llm_messages + [curr_state_msg],
                        LLMOption(json_mode=True, stream=True, top_p=0.1),
                    )
                )
            except Exception as exc:
                error_msg = (
                    f"An unexpected error occurred while generating the plan: {exc}."
                )
                self._log(error_msg)
                self.frontend_callback(
                    ConductorResponse(ConductorResponseType.LOG, error_msg)
                )
                raise exc

            self._log(f"Plan: {llm_response}")
            self.llm_messages.append(
                LLMMessage(
                    role=Role.USER.value,
                    content=self.prompt_factory.get_skeleton_curr_state_prompt(
                        current_step
                    ),
                )
            )
            self.llm_messages.append(
                LLMMessage(role=Role.ASSISTANT.value, content=llm_response)
            )

            try:
                plan: list[dict[str, Any]] = self._validate_plan(
                    parse_json(llm_response).get("plan", [])
                )
                self._accelerate_plan(plan)
                if self._pending_plan_feedback is not None:
                    self.llm_messages.append(
                        LLMMessage(
                            role=Role.USER.value, content=self._pending_plan_feedback
                        )
                    )
                    self._pending_plan_feedback = None
            except Exception as exc:
                message = f"Parsing error: {exc}. Please fix the issue and try again."
                self._log(message)
                self.llm_messages.append(
                    LLMMessage(
                        role=Role.USER.value,
                        content=message,
                    )
                )
                self.frontend_callback(
                    ConductorResponse(
                        ConductorResponseType.LOG, "Fixing error in produced plan..."
                    )
                )
                continue

            # Only the actions actually reached this step are recorded, so "recent
            # actions" (shown to Conductor next turn) always matches what happened —
            # including accelerated ones — rather than needing to be inferred from
            # environment state that the action log doesn't explain.
            executed_plan: list[dict[str, Any]] = []
            for action_plan in plan:
                executed_plan.append(action_plan)
                self._log(f"Executing action: {action_plan}")
                action_name: str = action_plan.get("action", "")
                action_args: dict = action_plan.get("args", {})

                self.frontend_callback(
                    ConductorResponse(
                        ConductorResponseType.LOG, f"Executing action: {action_name}..."
                    )
                )
                status = self._execute_action(
                    user_message, action_name, action_args, dataset_name
                )

                if status == ActionExecutionStatus.ERROR:
                    self.llm_messages.append(
                        LLMMessage(
                            role=Role.USER.value,
                            content=(
                                f"Remaining actions in this step were skipped because "
                                f"'{action_name}' failed. Address the issue above before "
                                "proceeding."
                            ),
                        )
                    )
                    break

            self.actions.append(str(executed_plan))

            step_end_time = time()
            llm = self.language_model_api.llm

            step_input_tokens = llm.total_input_tokens - prev_accumulated_in_tokens
            step_output_tokens = llm.total_output_tokens - prev_accumulated_out_tokens
            step_llm_time = llm.total_llm_time - prev_accumulated_llm_time
            step_cached_tokens = llm.total_cached_input_tokens - prev_accumulated_cached_tokens

            prev_accumulated_in_tokens = llm.total_input_tokens
            prev_accumulated_out_tokens = llm.total_output_tokens
            prev_accumulated_llm_time = llm.total_llm_time
            prev_accumulated_cached_tokens = llm.total_cached_input_tokens

            self._log_step_profiling(
                step_input_tokens,
                step_output_tokens,
                step_end_time - step_start_time,
                step_llm_time,
                step_cached_tokens,
            )

        if self.user_facing_response == "":
            self._log("Force produce user-facing response")
            self._handle_user_facing_communication(
                user_message, {}, dataset_name, forced=True
            )
            if self.user_facing_response == "":
                self.user_facing_response = (
                    "I wasn't able to fully resolve this within the available steps. "
                    "Could you clarify or narrow your request?"
                )

        yield ConductorResponse(
            (
                ConductorResponseType.PLAN_PROPOSAL
                if self._plan_mode
                else ConductorResponseType.FINAL_RESPONSE
            ),
            self.user_facing_response,
        )

        chat_end_time = time()
        self._log_overall_profiling(chat_start_time, chat_end_time)

    def _plan_information_needs(self, user_message: str, dataset_name: str) -> None:
        message = "Planning information needs..."
        self.frontend_callback(ConductorResponse(ConductorResponseType.LOG, message))
        self._log(message)
        planning_start_time = time()
        try:
            needs = "".join(
                self.language_model_api.chat(
                    [
                        LLMMessage(
                            role=Role.SYSTEM.value,
                            content=self.prompt_factory.get_information_needs_sys_prompt(),
                        ),
                        LLMMessage(
                            role=Role.USER.value,
                            content=self.prompt_factory.get_information_needs_user_prompt(
                                user_message, self.interaction_history
                            ),
                        ),
                    ],
                    LLMOption(stream=True, top_p=0.1),
                )
            ).strip()
        except Exception as exc:
            self._log(f"Information-needs planning failed, continuing without it: {exc}")
            return
        if not needs:
            self._log("Information-needs planning returned nothing, continuing without it.")
            return
        self._information_needs = needs

        action_plan = {
            "action": ActionNames.SITUATIONAL_ANALYSIS.value,
            "args": {
                "message": (
                    "Initial information-needs plan (provisional; revise as the "
                    f"data reveals more):\n{needs}"
                )
            },
        }
        self._log(f"Executing action: {action_plan}")
        self._execute_action(
            user_message, action_plan["action"], action_plan["args"], dataset_name
        )
        self.actions.append(str([action_plan]))

        llm = self.language_model_api.llm
        self._log_step_profiling(
            llm.total_input_tokens,
            llm.total_output_tokens,
            time() - planning_start_time,
            llm.total_llm_time,
            llm.total_cached_input_tokens,
        )

    def _validate_plan(self, plan: Any) -> list[dict[str, Any]]:
        if not isinstance(plan, list):
            error_msg = "Plan specified is not valid (not a list)."
            self._log(f"=> {error_msg}")
            raise ValueError(error_msg)
        if len(plan) == 0:
            error_msg = "Plan specified is empty."
            self._log(f"=> {error_msg}")
            raise ValueError(error_msg)
        if not all(isinstance(action_plan, dict) for action_plan in plan):
            error_msg = "Plan specified is not valid (not all entries are objects)."
            self._log(f"=> {error_msg}")
            raise ValueError(error_msg)

        executor_in_plan = False
        materializer_in_plan = False
        user_facing_in_plan = False
        table_retrieve_in_plan = False
        assumption_check_in_plan = False
        dataset_listing_in_plan = False

        for action_plan in plan:
            if action_plan.get("action") is None:
                error_msg = "Action specified is not valid (missing 'action' key)."
                self._log(f"=> {error_msg}")
                raise ValueError(error_msg)
            if not isinstance(action_plan.get("action"), str):
                error_msg = f"Action specified is not valid (not a string): {action_plan.get('action')}"
                self._log(f"=> {error_msg}")
                raise ValueError(error_msg)
            if not self.action_set.is_valid_conductor_action(
                action_plan.get("action", "")
            ):
                error_msg = (
                    f"Action specified is not valid: {action_plan.get('action')}"
                )
                self._log(f"=> {error_msg}")
                raise ValueError(error_msg)

            action = action_plan.get("action")
            if self._plan_mode and action in (
                ActionNames.MATERIALIZER.value,
                ActionNames.PYTHON_EXECUTOR.value,
            ):
                error_msg = (
                    f"'{action}' is not available in plan mode. Plan mode stops at "
                    f"proposing (T,S) — call {ActionNames.USER_FACING_COMMUNICATION.value} "
                    "to present the proposal instead."
                )
                self._log(f"=> {error_msg}")
                raise ValueError(error_msg)
            if action == ActionNames.PYTHON_EXECUTOR.value:
                executor_in_plan = True
            elif action == ActionNames.USER_FACING_COMMUNICATION.value:
                user_facing_in_plan = True
            elif action == ActionNames.MATERIALIZER.value:
                materializer_in_plan = True
            elif action == ActionNames.TABLE_RETRIEVE.value:
                table_retrieve_in_plan = True
            elif action == ActionNames.CONTEXT_EXTRACTION.value:
                assumption_check_in_plan = True
            elif action == ActionNames.DATASET_LISTING.value:
                dataset_listing_in_plan = True

        # Strip user-facing communication when it co-occurs with execution actions
        triggering_actions = [
            name
            for present, name in (
                (executor_in_plan, ActionNames.PYTHON_EXECUTOR.value),
                (materializer_in_plan, ActionNames.MATERIALIZER.value),
                (table_retrieve_in_plan, ActionNames.TABLE_RETRIEVE.value),
                (assumption_check_in_plan, ActionNames.CONTEXT_EXTRACTION.value),
                (dataset_listing_in_plan, ActionNames.DATASET_LISTING.value),
            )
            if present
        ]
        if triggering_actions and user_facing_in_plan:
            self._log(
                f"==> Removing {ActionNames.USER_FACING_COMMUNICATION.value} from plan "
                f"due to co-occurrence with: {triggering_actions}."
            )
            plan = [
                action_plan
                for action_plan in plan
                if action_plan.get("action")
                != ActionNames.USER_FACING_COMMUNICATION.value
            ]
            self._pending_plan_feedback = (
                f"Note: {ActionNames.USER_FACING_COMMUNICATION.value} was removed from "
                f"your last plan because it was batched together with "
                f"{', '.join(triggering_actions)} in the same step. "
                f"{ActionNames.USER_FACING_COMMUNICATION.value} must be issued in its own "
                "subsequent step, after the results of those actions are reflected in the "
                f"environment, so your response is grounded in what actually happened. Do "
                f"not combine {ActionNames.USER_FACING_COMMUNICATION.value} with execution "
                "actions in the same step."
            )

        return plan

    def _execute_action(
        self,
        user_message: str,
        action_name: str,
        action_args: dict[str, Any],
        dataset_name: str,
    ) -> ActionExecutionStatus:
        handler = self._action_handlers.get(action_name)
        if handler is None:
            outcome = f"Tool calling failed; {action_name} is unknown"
            status = ActionExecutionStatus.ERROR
        else:
            outcome, status = handler(user_message, action_args, dataset_name)

        self.llm_messages.append(LLMMessage(role=Role.USER.value, content=outcome))

        return status

    def _accelerate_plan(self, plan: list[dict[str, Any]]) -> None:
        """
        Expands `plan` in place with deterministic prerequisite/follow-up actions,
        all in one pass before any action in it executes.

        No plan-mode awareness is needed here: this is only ever called (from
        `chat()`) after `_validate_plan` has already raised on any MATERIALIZER/
        PYTHON_EXECUTOR entry when `self._plan_mode` is True, so those action
        names structurally cannot appear in `plan` by the time this runs — the
        rules below are naturally inert in plan mode without an explicit check.
        """
        will_T_materialized = self.state.is_T_materialized
        effective_S = self.state.S
        will_S_executed = self.state.is_S_executed

        i = 0
        while i < len(plan):
            action = plan[i].get("action")

            if action == ActionNames.STATE_MANIPULATION.value:
                args = plan[i].get("args", {})
                args = args if isinstance(args, dict) else {}
                if args.get("T") is not None and len(args["T"]) > 0:
                    will_T_materialized = False
                    will_S_executed = False
                if args.get("S") is not None:
                    effective_S = args["S"]
                    will_S_executed = False

            elif action == ActionNames.PYTHON_EXECUTOR.value:
                if not will_T_materialized and len(self.state.T.keys()) > 0:
                    self._log(
                        f"=> Accelerate: inserting {ActionNames.MATERIALIZER.value} "
                        f"before {ActionNames.PYTHON_EXECUTOR.value} (T not yet "
                        "materialized)."
                    )
                    auto_mode = (
                        MaterializerMode.UPDATE.value
                        if self.materializer._saved_intermediate_tables
                        else MaterializerMode.FRESH.value
                    )
                    plan.insert(
                        i,
                        {
                            "action": ActionNames.MATERIALIZER.value,
                            "args": {"mode": auto_mode},
                        },
                    )
                    will_T_materialized = True
                    continue  # re-visit this index; it now holds the inserted action
                will_S_executed = True
                if not any(
                    p.get("action") == ActionNames.USER_FACING_COMMUNICATION.value
                    for p in plan
                ):
                    self._log(
                        f"=> Accelerate: queuing "
                        f"{ActionNames.USER_FACING_COMMUNICATION.value} after "
                        f"{ActionNames.PYTHON_EXECUTOR.value}."
                    )
                    plan.append(
                        {
                            "action": ActionNames.USER_FACING_COMMUNICATION.value,
                            "args": {},
                        }
                    )

            elif action == ActionNames.MATERIALIZER.value:
                will_T_materialized = True
                if (
                    len(effective_S) > 0
                    and not will_S_executed
                    and not any(
                        p.get("action") == ActionNames.PYTHON_EXECUTOR.value
                        for p in plan
                    )
                ):
                    self._log(
                        f"=> Accelerate: queuing {ActionNames.PYTHON_EXECUTOR.value} "
                        f"after {ActionNames.MATERIALIZER.value}."
                    )
                    plan.append(
                        {"action": ActionNames.PYTHON_EXECUTOR.value, "args": {}}
                    )

            i += 1

    def _handle_situational_analysis(
        self, user_message: str, action_args: dict[str, Any], dataset_name: str
    ) -> tuple[str, ActionExecutionStatus]:
        message = action_args.get("message")
        if not isinstance(message, str):
            error_msg = "=> `args` must be an object with a `message` property"
            self._log(f"=> {error_msg}")
            return error_msg, ActionExecutionStatus.ERROR
        if len(message.strip()) == 0:
            error_msg = "=> `message` must be a non-empty string"
            self._log(f"=> {error_msg}")
            return error_msg, ActionExecutionStatus.ERROR
        success_msg = f"You did a situational analysis: {message}"
        self._log(f"=> {success_msg}")
        return success_msg, ActionExecutionStatus.SUCCESS

    def _handle_user_facing_communication(
        self,
        user_message: str,
        action_args: dict[str, Any],
        dataset_name: str,
        forced: bool = False,
    ) -> tuple[str, ActionExecutionStatus]:
        try:
            message = self.action_set.user_facing_communication(
                planning_messages=self.llm_messages,
                user_message=user_message,
                interaction_history=self.interaction_history,
                forced=forced,
                plan_mode=self._plan_mode,
            )
        except Exception as e:
            self._log(f"=> {e}")
            return str(e), ActionExecutionStatus.ERROR
        self.user_facing_response = message
        success_msg = f"You communicated to the user: {message}"
        self._log(success_msg)
        return success_msg, ActionExecutionStatus.SUCCESS

    def _handle_table_retrieve(
        self, user_message: str, action_args: dict[str, Any], dataset_name: str
    ) -> tuple[str, ActionExecutionStatus]:
        self._log(f"Table Retrieve request with params: {action_args}")
        if not isinstance(action_args, dict):
            error_msg = "`args` must be an object with `prompts` and/or `tables`"
            self._log(f"=> {error_msg}")
            return error_msg, ActionExecutionStatus.ERROR
        prompts = action_args.get("prompts") or []
        names = action_args.get("tables") or []
        for key, value in (("prompts", prompts), ("tables", names)):
            if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
                error_msg = f"`{key}` must be a list of strings"
                self._log(f"=> {error_msg}")
                return error_msg, ActionExecutionStatus.ERROR
        if not prompts and not names:
            error_msg = "Provide `prompts` (to search) and/or `tables` (names, `*` allowed)"
            self._log(f"=> {error_msg}")
            return error_msg, ActionExecutionStatus.ERROR
        try:
            datasets = self.dataset_ctx.resolve(action_args.get("datasets"))
        except ValueError as e:
            self._log(f"=> {e}")
            return str(e), ActionExecutionStatus.ERROR

        new_tables: list[AbstractDocument] = []
        found_by: dict[str, list[str]] = {}
        for ds in datasets:
            tables, topics = self._retrieve_tables_from(prompts, ds) if prompts else ([], {})
            new_tables += tables
            for key, queries in topics.items():
                found_by.setdefault(key, []).extend(queries)
        missing: list[str] = []
        if names:
            loaded, missing = self.action_set.load_tables_by_name(names, datasets, 3)
            new_tables += loaded
            for doc in loaded:
                found_by.setdefault(table_key(doc), []).append("by name")

        self.retrieved_tables, replaced = merge_retrieved(self.retrieved_tables, new_tables)
        for key, queries in found_by.items():
            known = self.found_by.setdefault(key, [])
            known.extend(q for q in queries if q not in known)
        self.latest_retrieval = {table_key(doc) for doc in new_tables}

        self._log(f"Retrieved tables:\n {[i.doc_id for i in new_tables]}")
        try:
            self.join_paths = self.action_set.discover_join_paths(self.retrieved_tables)
        except Exception as e:
            self._log(f"=> Error during join path extraction: {e}")
        success_msg = (
            f"Table Retrieve returned {len(new_tables)} table(s); they are added to "
            "`RETRIEVED TABLES` and shown with sample rows."
        )
        if missing:
            success_msg += f" Not found: {', '.join(missing)}."
        if replaced:
            success_msg += " Note: " + " ".join(replaced)
        if self.dataset_ctx.multi:
            success_msg += self._multi_dataset_retrieval_notes(datasets)
        self._log(success_msg)
        self._log_table_repr_tokens(self.retrieved_tables)
        return success_msg, ActionExecutionStatus.SUCCESS

    def _retrieve_tables_from(
        self, prompts: list[str], dataset_name: str
    ) -> tuple[list[AbstractDocument], dict[str, list[str]]]:
        """
        Retrieves one dataset's tables for `prompts`, deduplicated (and optionally
        column-compacted), with the prompts that found each table.
        """
        retrieved = self.action_set.retrieve_multi_topic_documents(
            prompts,
            RetrieverType.PNEUMA_RETRIEVER,
            dataset_name,
            10,
            True,
            3,
        )

        # Deduplicate: same table may appear for multiple prompts — keep first occurrence
        seen: set[str] = set()
        deduped: list[AbstractDocument] = []
        found_by: dict[str, list[str]] = {}
        for doc in retrieved:
            topic = doc.metadata.get("topic")
            if topic and topic not in found_by.setdefault(table_key(doc), []):
                found_by[table_key(doc)].append(topic)
            if doc.doc_id not in seen:
                seen.add(doc.doc_id)
                deduped.append(doc)

        if self.config.COLUMN_COMPACTION_ENABLED:
            from pneuma_seeker.services.core.ir_system.retriever.impl.attribute_retriever import (
                retrieve_attribute,
            )

            deduped = retrieve_attribute(
                prompts,
                deduped,  # type: ignore
                dataset_name,
                self.language_model_api,
                alpha=self.config.COLUMN_COMPACTION_ALPHA,
                sim_threshold=self.config.COLUMN_COMPACTION_SIM_THRESHOLD,
                use_llm_threshold=self.config.COLUMN_COMPACTION_USE_LLM_THRESHOLD,
            )
        return deduped, found_by

    def _multi_dataset_retrieval_notes(self, datasets: list[str]) -> str:
        """Returns the tribal knowledge of datasets first searched this turn."""
        notes = ""
        for ds in datasets:
            if ds in self._memory_datasets_seen:
                continue
            self._memory_datasets_seen.add(ds)
            known = {e["memory_id"] for e in self.used_memory_entries}
            entries = [e for e in self._fetch_tribal_knowledge(ds) if e["memory_id"] not in known]
            if entries:
                self.used_memory_entries.extend(entries)
                notes += f"\nFor dataset `{ds}`:\n" + self.prompt_factory.get_tribal_knowledge_prompt(entries)
        return notes

    def _fetch_tribal_knowledge(self, dataset_name: str) -> list[dict[str, Any]]:
        """Fetches tribal knowledge for `dataset_name` matching this turn's information needs (none if disabled)."""
        if not self.config.ENABLE_TRIBAL_KNOWLEDGE:
            return []
        try:
            entries = self.tribal_knowledge_retriever.retrieve(
                dataset_name,
                self._memory_group_ids,
                self._tribal_knowledge_queries,
                chat_id=self.chat_id,
            )
        except Exception as exc:
            self._log(f"Tribal knowledge retrieval failed, continuing without it: {exc}")
            return []
        self._log(
            f"Tribal knowledge: {len(entries)} entries matched "
            f"{len(self._tribal_knowledge_queries)} information need(s) "
            f"(dataset={dataset_name}, group_ids={self._memory_group_ids})"
        )
        return entries

    def _handle_web_search(
        self, user_message: str, action_args: dict[str, Any], dataset_name: str
    ) -> tuple[str, ActionExecutionStatus]:
        self._log(f"Web Search request with params: {action_args}")
        if not isinstance(action_args, dict):
            error_msg = "=> `args` must be an object with a `prompt` property"
            self._log(f"=> {error_msg}")
            return error_msg, ActionExecutionStatus.ERROR
        if "prompt" not in action_args:
            error_msg = "=> `args` must have a `prompt` property"
            self._log(f"=> {error_msg}")
            return error_msg, ActionExecutionStatus.ERROR
        retrieved_docs = self.action_set.retrieve_documents(
            action_args["prompt"], RetrieverType.WEB_SEARCH, dataset_name
        )
        self.web_search_result = retrieved_docs[0] if len(retrieved_docs) > 0 else None
        if self.web_search_result is None:
            return (
                "No relevant information was found from Web Search.",
                ActionExecutionStatus.SUCCESS,
            )
        return (
            "Successfully retrieved information from Web Search. Notice that the `WEB SEARCH RESULT` has been updated.",
            ActionExecutionStatus.SUCCESS,
        )

    def _handle_web_crawl(
        self, user_message: str, action_args: dict[str, Any], dataset_name: str
    ) -> tuple[str, ActionExecutionStatus]:
        self._log(f"Web Crawl request with params: {action_args}")
        if not isinstance(action_args, dict):
            error_msg = "=> `args` must be an object with a `url` property"
            self._log(f"=> {error_msg}")
            return error_msg, ActionExecutionStatus.ERROR
        if "url" not in action_args:
            error_msg = "=> `args` must have a `url` property"
            self._log(f"=> {error_msg}")
            return error_msg, ActionExecutionStatus.ERROR
        retrieved_docs = self.action_set.retrieve_documents(
            action_args["url"], RetrieverType.WEB_CRAWL, dataset_name
        )
        self.web_crawl_result = retrieved_docs[0] if len(retrieved_docs) > 0 else None
        if self.web_crawl_result is None:
            success_msg = "No relevant information was found from Web Crawl."
            self._log(success_msg)
            return success_msg, ActionExecutionStatus.SUCCESS
        success_msg = "Successfully retrieved information from Web Crawl. Notice that the `WEB CRAWL RESULT` has been updated."
        self._log(success_msg)
        return success_msg, ActionExecutionStatus.SUCCESS

    def _handle_table_enumeration(
        self, user_message: str, action_args: dict[str, Any], dataset_name: str
    ) -> tuple[str, ActionExecutionStatus]:
        self._log(f"Table Enumerator request with params: {action_args}")
        if not isinstance(action_args, dict):
            error_msg = "=> `args` must be an object with a `pattern` property"
            self._log(f"=> {error_msg}")
            return error_msg, ActionExecutionStatus.ERROR
        if "patterns" not in action_args:
            error_msg = "=> `args` must have a `patterns` property"
            self._log(f"=> {error_msg}")
            return error_msg, ActionExecutionStatus.ERROR
        if not isinstance(action_args["patterns"], list) or not all(
            isinstance(p, str) for p in action_args["patterns"]
        ):
            error_msg = "=> `patterns` must be a list of strings"
            self._log(f"=> {error_msg}")
            return error_msg, ActionExecutionStatus.ERROR
        if not all(len(p.strip()) > 0 for p in action_args["patterns"]):
            error_msg = "=> `patterns` must be a list of non-empty strings"
            self._log(f"=> {error_msg}")
            return error_msg, ActionExecutionStatus.ERROR
        try:
            datasets = self.dataset_ctx.resolve(
                action_args.get("datasets")
                or (self.dataset_ctx.datasets_of(self.retrieved_tables) if self.dataset_ctx.multi else None)
            )
        except ValueError as e:
            self._log(f"=> {e}")
            return str(e), ActionExecutionStatus.ERROR
        enumerated: list[AbstractDocument] = []
        for ds in datasets:
            enumerated += self.action_set.retrieve_multi_topic_documents(
                action_args["patterns"], RetrieverType.ENUMERATOR, ds, 20, True, 2
            )
        if self.dataset_ctx.multi:
            self.enumerated_tables, _ = merge_retrieved(self.enumerated_tables, enumerated)
            # Enumerated tables are handed to the Materializer alongside the
            # retrieved ones, so names must not clash across datasets.
            retrieved_ds = {t.doc_id: dataset_of(t) for t in self.retrieved_tables}
            self.enumerated_tables = [
                t for t in self.enumerated_tables
                if retrieved_ds.get(t.doc_id, dataset_of(t)) == dataset_of(t)
            ]
        else:
            self.enumerated_tables = enumerated
        success_msg = f"Enumerated table IDs based on these patterns: {action_args['patterns']}. If there are any matches, the IDs will be reflected in `OTHER TABLE IDS WITH SIMILAR NAMING PATTERNS`."
        self._log(success_msg)
        return success_msg, ActionExecutionStatus.SUCCESS

    def _handle_dataset_listing(
        self, user_message: str, action_args: dict[str, Any], dataset_name: str
    ) -> tuple[str, ActionExecutionStatus]:
        self._log(f"{ActionNames.DATASET_LISTING.value} request with params: {action_args}")
        listing = self.action_set.list_datasets(list(self.dataset_ctx.accessible))
        self._log(f"=> {listing}")
        return listing, ActionExecutionStatus.SUCCESS

    def _handle_state_manipulation(
        self, user_message: str, action_args: dict[str, Any], dataset_name: str
    ) -> tuple[str, ActionExecutionStatus]:
        self._log(f"State Manipulation request with params: {action_args}")
        if not isinstance(action_args, dict):
            error_msg = "`args` must be an object"
            self._log(f"=> {error_msg}")
            return error_msg, ActionExecutionStatus.ERROR

        T: dict[str, list[str]] | None = action_args.get("T")
        column_descriptions: dict[str, dict[str, str]] | None = action_args.get(
            "column_descriptions"
        )
        column_sources = action_args.get("column_sources")
        S: str | None = action_args.get("S")
        resolutions = action_args.get("need_resolutions") or {}

        def error(msg: str) -> tuple[str, ActionExecutionStatus]:
            self._log(f"=> {msg}")
            return msg, ActionExecutionStatus.ERROR

        is_T_modified = bool(T)
        if T:
            if column_descriptions is None:
                return error("If you want to change T, make sure to also define column_descriptions.")
            if not isinstance(column_sources, dict):
                return error(
                    "If you want to change T, also define column_sources: for each table and column, "
                    'a list of "<dataset>.<table>.<column>" it comes from.'
                )
            missing = [
                f"{t}.{c}" for t, cols in T.items() for c in cols
                if not isinstance((column_sources.get(t) or {}).get(c), list)
            ]
            if missing:
                return error(f"column_sources must give a list for every column of T; missing: {', '.join(missing)}")
        if not isinstance(resolutions, dict) or not all(
            str(k).isdigit() and 1 <= int(k) <= len(self._needs) and isinstance(v, str) and v.strip()
            for k, v in resolutions.items()
        ):
            return error(
                f"need_resolutions must map need numbers (1-{len(self._needs)}) to how each is resolved."
            )
        if not is_T_modified and S is None:
            return error("No modification is done.")

        resolved = {**self._need_resolutions, **{int(k): v.strip() for k, v in resolutions.items()}}
        will_be_complete = bool(T or self.state.T) and (S is not None or bool(self.state.S))
        unresolved = [i for i in range(1, len(self._needs) + 1) if i not in resolved]
        if will_be_complete and unresolved:
            return error(
                f"Unresolved information needs: {', '.join(map(str, unresolved))}. When T and S are both "
                "defined, give need_resolutions for every need: what resolves it (a column you saw, a "
                f"{ActionNames.CONTEXT_EXTRACTION.value} result, a tribal-knowledge note, the request's own "
                "wording) or the reading you adopted."
            )
        self._need_resolutions = resolved

        warnings = ""
        if T and column_descriptions is not None and isinstance(column_sources, dict):  # validated above
            # STATE_MANIPULATION is a pure in-memory schema operation.
            # MATERIALIZER owns the DB lifecycle of T tables (drop/create).
            self.state.T = {
                schema_id: Table(
                    doc_id=schema_id,
                    retriever_type=RetrieverType.CONDUCTOR,
                    content=DataFrame(columns=T[schema_id]),
                    metadata={},
                    path=schema_id,
                )
                for schema_id in T
            }
            self.state.column_descriptions = column_descriptions
            self.state.column_sources = {
                t: {c: [str(e) for e in column_sources[t][c]] for c in cols} for t, cols in T.items()
            }
            self.state.is_T_materialized = False
            self.state.is_S_executed = False  # S must be re-run if T changes.
            _, unmatched = source_tables(self.state.column_sources, self._source_candidates())
            if unmatched:
                warnings = (
                    f" Warning: these column sources match no retrieved or external table: "
                    f"{', '.join(unmatched)}. The Materializer only receives the tables T's sources name."
                )

        if S is not None:
            self.state.S = S
            self.state.is_S_executed = False
            self.state.s_description = ""

        if is_T_modified and S is not None:
            success_msg = "Successfully modified both T and S."
        elif is_T_modified:
            success_msg = "Successfully modified T."
        else:
            success_msg = "Successfully modified S."
        success_msg += warnings
        self._log(success_msg)
        return success_msg, ActionExecutionStatus.SUCCESS

    def _spotlight(self) -> set[str]:
        """Tables shown with sample rows: the latest retrieval's, and those T's sources use."""
        used, _ = source_tables(self.state.column_sources, self._source_candidates())
        return self.latest_retrieval | used

    def _source_candidates(self) -> list[AbstractDocument]:
        """Returns the tables T's column sources may name."""
        return self.retrieved_tables + self.enumerated_tables + self.external_tables

    def _handle_materializer(
        self, user_message: str, action_args: dict[str, Any], dataset_name: str
    ) -> tuple[str, ActionExecutionStatus]:
        if len(self.state.T.keys()) == 0:
            error_msg = "T has to already be defined before calling Materializer"
            self._log(f"=> {error_msg}")
            return error_msg, ActionExecutionStatus.ERROR
        note = ""
        if isinstance(action_args, dict) and "note" in action_args:
            note = action_args["note"]
        mode = (
            action_args.get("mode", MaterializerMode.FRESH.value)
            if isinstance(action_args, dict)
            else MaterializerMode.FRESH.value
        )
        update_mode = mode == MaterializerMode.UPDATE.value
        self._log(f"Materializer called (note: {note}, mode={mode})")

        # The Materializer gets only the tables T's column sources name.
        used, _ = source_tables(self.state.column_sources, self._source_candidates())
        contract_tables = [
            doc for doc in self.retrieved_tables + self.enumerated_tables if table_key(doc) in used
        ]
        try:
            (
                _,
                web_search_result,
                web_crawl_result,
                _,
                materialized_T_dfs,
            ) = self.materializer.materialize_T(
                {T_id: T_doc.content for T_id, T_doc in self.state.T.items()},
                self.state.column_descriptions,
                self.state.S,
                note,
                update_mode,
                self.external_tables,
                contract_tables,
                self.web_search_result,
                self.web_crawl_result,
                dataset_name=dataset_name,
                dataset_ctx=self.dataset_ctx,
                column_sources=self.state.column_sources,
            )
        except MaterializationIncomplete as exc:
            error_msg = (
                f"Materialization did not complete: {exc} Revise T or its column sources (e.g., "
                f"retrieve a missing source table and name it), then call {ActionNames.MATERIALIZER.value} again."
            )
            self._log(f"=> {error_msg}")
            return error_msg, ActionExecutionStatus.ERROR

        if web_search_result is not None:
            self.web_search_result = web_search_result
        if web_crawl_result is not None:
            self.web_crawl_result = web_crawl_result
        for T_id, T_df in materialized_T_dfs.items():
            self.state.T[T_id].content = T_df

        self.state.is_T_materialized = True
        success_msg = "Successfully materialized T."
        self._log(success_msg)
        return success_msg, ActionExecutionStatus.SUCCESS

    def _handle_python_executor(
        self, user_message: str, action_args: dict[str, Any], dataset_name: str
    ) -> tuple[str, ActionExecutionStatus]:
        self._log(f"{ActionNames.PYTHON_EXECUTOR.value} called")
        if len(self.state.T.keys()) == 0:
            error_msg = f"T has not been defined. Please define it first before calling {ActionNames.PYTHON_EXECUTOR.value}."
            self._log(f"=> {error_msg}")
            return error_msg, ActionExecutionStatus.ERROR

        if len(self.state.S) == 0:
            error_msg = f"S is still empty, which means there is nothing to execute. Please define S first, then ensure T has been materialized using Materializer, and finally, you can call {ActionNames.PYTHON_EXECUTOR.value} again."
            self._log(f"=> {error_msg}")
            return error_msg, ActionExecutionStatus.ERROR
        try:
            execution_result = self.action_set.execute_code(
                self.state.S, "conductor_s_execution"
            )
            execution_result_str = dataframe_to_preview_str(execution_result)
            self._log(f"Script (S) execution result: {execution_result_str}")
            # An empty or all-NULL result is almost always a defect in S, but the
            # accelerated plan would answer the user in this same step. Hand control
            # back for each new S that gives one (up to MAX_DEGENERATE_HANDBACKS a
            # turn); running the same S again accepts its result.
            if (
                (execution_result.empty or execution_result.isna().all().all())
                and self.state.S not in self._degenerate_scripts
                and len(self._degenerate_scripts) < MAX_DEGENERATE_HANDBACKS
            ):
                self._degenerate_scripts.add(self.state.S)
                kind = "no rows" if execution_result.empty else "only NULL/NaN values"
                warning = (
                    f"S ran but produced {kind}:\n{execution_result_str}\n"
                    "This is almost always a defect in S or T (e.g., a filter or pattern "
                    "that matched nothing, a failed cast, or a join on mismatched keys), "
                    "not a finding about the data. Investigate what your filters actually "
                    "match and fix S before answering. If you confirm the empty result is "
                    "genuinely correct, run the same S again to accept it, then answer."
                )
                self._log(f"=> {warning}")
                return warning, ActionExecutionStatus.ERROR
            self.state.is_S_executed = True
            return (
                f"Executed S, which resulted in this output: {execution_result_str}",
                ActionExecutionStatus.SUCCESS,
            )
        except Exception as e:
            error_msg = f"Error during script (S) execution: {e}"
            self._log(f"=> {error_msg}")
            return error_msg, ActionExecutionStatus.ERROR

    def _handle_context_extraction(
        self, user_message: str, action_args: dict[str, Any], dataset_name: str
    ) -> tuple[str, ActionExecutionStatus]:
        self._log(f"Context Extraction request with params: {action_args}")
        if not isinstance(action_args, dict):
            error_msg = "=> `args` must be an object with an `uncertainties` property"
            self._log(f"=> {error_msg}")
            return error_msg, ActionExecutionStatus.ERROR

        # Backwards compat: old-style {"code": "..."} arg
        if "code" in action_args and "uncertainties" not in action_args:
            self._log("=> Falling back to legacy code-based context extraction.")
            try:
                execution_result = self.action_set.execute_code(
                    action_args["code"], "conductor_assumption_check"
                )
                execution_result_str = dataframe_to_preview_str(execution_result)
                self._log(f"Legacy Context Extraction result: {execution_result_str}")
                try:
                    self.db_api.drop_relation(self.user_id, self.chat_id, "conductor_assumption_check")
                except Exception as cleanup_exc:
                    self._log(f"Cleanup warning (conductor_assumption_check): {cleanup_exc}")
                return (
                    f"Executed Context Extraction, which resulted in this output: {execution_result_str}",
                    ActionExecutionStatus.SUCCESS,
                )
            except Exception as e:
                error_msg = f"Error during Context Extraction: {e}"
                self._log(f"=> {error_msg}")
                return error_msg, ActionExecutionStatus.ERROR

        uncertainties = action_args.get("uncertainties")
        if not isinstance(uncertainties, list) or len(uncertainties) == 0:
            error_msg = "=> `uncertainties` must be a non-empty list of {table_ids, question} objects"
            self._log(f"=> {error_msg}")
            return error_msg, ActionExecutionStatus.ERROR

        # Enumerated tables are handed to Materializer too, so they must be
        # probeable here; otherwise tables found by enumeration can't be verified.
        retrieved_ids = {doc.doc_id for doc in self.retrieved_tables}
        available_tables = (
            self.retrieved_tables
            + [doc for doc in self.enumerated_tables if doc.doc_id not in retrieved_ids]
            + self.external_tables
        )
        summary, log_msgs = self.action_set.run_context_extraction(
            uncertainties, available_tables, "conductor_assumption_check"
        )
        for log_msg in log_msgs:
            self.frontend_callback(
                ConductorResponse(ConductorResponseType.LOG, log_msg)
            )
        self._log(f"Context Extraction summary: {summary}")
        try:
            self.db_api.drop_relation(self.user_id, self.chat_id, "conductor_assumption_check")
        except Exception as cleanup_exc:
            self._log(f"Cleanup warning (conductor_assumption_check): {cleanup_exc}")
        return (
            f"Context Extraction result:\n{summary}",
            ActionExecutionStatus.SUCCESS,
        )

    def _reset_conductor(self):
        self.user_facing_response = ""
        self.actions = []
        self.llm_messages = []
        self._pending_plan_feedback = None
        self._plan_mode = False
        self._degenerate_scripts = set()
        self._information_needs = None
        self._needs = []
        self._need_resolutions = {}

        self.language_model_api.llm.reset_metrics()

    def _log_step_profiling(
        self,
        input_tokens: int,
        output_tokens: int,
        total_time: float,
        llm_time: float,
        cached_tokens: int = 0,
    ) -> None:
        self._log(
            f"[STEP PROFILING] Time taken: {format_timing(total_time, llm_time)}"
        )
        self._log(
            f"[STEP PROFILING] Input tokens: {input_tokens} ({cached_tokens} cached), "
            f"Output tokens: {output_tokens}"
        )

    def _log_overall_profiling(self, start_time: float, end_time: float) -> None:
        llm = self.language_model_api.llm
        total_time = end_time - start_time
        llm_time = llm.total_llm_time
        self._log(
            f"[OVERALL PROFILING] Total Time taken: {format_timing(total_time, llm_time)}"
        )
        self._log(
            f"[OVERALL PROFILING] Total Input tokens: {llm.total_input_tokens} "
            f"({llm.total_cached_input_tokens} cached), Total Output tokens: {llm.total_output_tokens}"
        )

    def _log_table_repr_tokens(self, tables: list[AbstractDocument]) -> None:
        text = convert_retrieval_results_to_str(tables)
        try:
            enc = encoding_for_model("o4-mini")
            n = len(enc.encode(text))
            self._log(
                f"[PROFILING] Retrieved tables repr: ~{n} tokens (tiktoken approx)"
            )
        except Exception:
            n = len(text.split())
            self._log(
                f"[PROFILING] Retrieved tables repr: ~{n} tokens (whitespace approx)"
            )

    def _log(self, text):
        formatted_log(self.logger, "Conductor", text)

    def set_prov_graph(self, prov_graph: ProvenanceGraph) -> None:
        """
        Replaces the provenance graph and propagate it to subcomponents.
        This is important when restoring a session from persistence; the ActionSet
        and Materializer both keep their own references.
        """
        self.prov_graph = prov_graph
        self.action_set.prov_graph = prov_graph
        self.materializer.prov_graph = prov_graph
