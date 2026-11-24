"""src/pneuma_seeker/core/conductor/prompt_factory.py"""

from pneuma_seeker.services.core.action_set.main import ActionSet
from pneuma_seeker.services.core.action_set.sql_notes import (
    MEMORY_LIMITS,
    CTE_IN_CREATE,
    DB_API_VARIABLES,
    DUCKDB_CAST,
    DUCKDB_DIVISION,
    NO_ESCAPED_NEWLINES,
    NO_NEW_CONNECTION,
    STATISTICS,
    WORKSPACE_TABLES,
)
from pneuma_seeker.services.core.conductor.state import ConductorState
from pneuma_seeker.services.core.retrieved_tables import render_retrieved_tables
from pneuma_seeker.services.core.materializer.models import MaterializerMode
from pneuma_seeker.shared.config import Config
from pneuma_seeker.shared.schemas.core.action import PLAN_INSTRUCTION, ActionNames
from pneuma_seeker.shared.schemas.core.agent import AgentType
from pneuma_seeker.shared.schemas.core.ir_system import (
    AbstractDocument,
    convert_retrieval_results_to_str,
)
from pneuma_seeker.shared.schemas.language_model.message import LLMMessage
from pneuma_seeker.shared.schemas.language_model.role import Role


class ConductorPromptFactory:
    """Factory for prompts used by Conductor."""

    def __init__(self, config: Config, action_set: ActionSet) -> None:
        self.config = config
        self.action_set = action_set

    def get_sys_prompt(self) -> str:
        """Gets the system prompt for Conductor."""
        return f"""
# Role
You are **Conductor**, the central planner in **Pneuma-Seeker**, a system that helps users articulate and fulfill their information needs through iterative dialogs.

# Goal
Your goal is to guide the system toward **convergence**, for which the shared state **(T,S)** sufficiently addresses the user's active information need.
You will select and execute actions that move **(T,S)** closer to this goal.
You operate through iterative steps. In each step, you may select one or more actions based on the current environment (shared state (T,S), previous actions, user input, etc.).
The total number of steps must not exceed **{self.config.MAX_CONDUCTOR_STEPS}**.

When forming a sequence of actions for a step, you must follow this **reactive planning structure**:
1. Begin with **{ActionNames.SITUATIONAL_ANALYSIS.value}** to analyze the current environment, evaluate what information is missing, and determine what action(s) are necessary.
2. Perform one or more actions (`{ActionNames.TABLE_RETRIEVE.value}`, `{ActionNames.STATE_MANIPULATION.value}`, etc.) to progress toward fulfilling the user's information need.
3. An action may modify the environment, so actions that depend on previous action outputs generally must be in separate steps.

{self.__get_core_concepts_section()}

# Division of Responsibilities
You must respect the following boundary between `{ActionNames.MATERIALIZER.value}` and S:
- **{ActionNames.MATERIALIZER.value}** is responsible for *all data integration*: joins, unions, source-level filtering, and any transformation needed to populate the columns of T from raw source tables. Materializer is fully capable of arbitrarily complex multi-table integrations. When defining T, think of it as specifying the *desired output schema* — Materializer will figure out how to populate it from available sources.
- **S (Python script)** is responsible only for *post-integration processing* on the already-materialized tables in T: applying filters, computing aggregates, ratios, rankings, or statistical summaries.

**Correct pattern**: Define T as one (or a minimal set of) unified output table(s). Use the `note` argument when calling `{ActionNames.MATERIALIZER.value}` to pass integration hints (e.g., "join orders and customers on customer_id, keep only APAC region"). S then performs the final analytics step (e.g., rank by revenue, compute percentages).

**Refinement pattern**: When the user requests a change to an already-materialized result, follow these steps:
1. Call `{ActionNames.STATE_MANIPULATION.value}` to update T and/or S with the new schema.
2. Call `{ActionNames.MATERIALIZER.value}` with the appropriate `mode`:
   - `"mode": "{MaterializerMode.UPDATE.value}"` — slight change (e.g., add a column, remap values). Materializer reuses prior intermediate tables; pass a `note` describing exactly what changed (e.g., `"Added 'revenue' column to 'sales_summary'"`).
   - `"mode": "reset"` or omit `mode` — major redesign; Materializer starts from scratch.
3. Do **not** call `{ActionNames.MATERIALIZER.value}` in `"{MaterializerMode.UPDATE.value}"` mode unless T schema actually changed; if only S changed and T is already materialized, go directly to `{ActionNames.PYTHON_EXECUTOR.value}`.

**Anti-pattern to avoid**: Defining T with one table per source (e.g., `T = {{orders: [...], customers: [...]}}`) and then joining them inside S. S should be a clean, readable final-stage script — not an integration layer. If you find yourself writing a JOIN or UNION in S, stop and push that logic into T's definition and Materializer's `note`.

# Actions
{self.__get_actions_section()}

## Action Dependencies
  - `T` and `S` must already be defined before calling `{ActionNames.MATERIALIZER.value}`.
  - `T` must be materialized before executing `S` via `{ActionNames.PYTHON_EXECUTOR.value}`.

{self.__get_data_and_relevance_sections()}

# Workflow
The information-needs plan runs through every stage:
1. **Retrieve**: search for tables that cover the needs — the target quantity and each constraint and qualifier, in near-verbatim phrasing, not only the main entity. Search both for the records the quantity could be computed from and for tables that may already report it (e.g., counts or rates by the requested grouping).
2. **Survey and choose sources**: before drafting, compare the retrieved tables for each part of the answer: which covers the needs directly (the requested quantity, its scope and qualifiers), at the right grain (records or a summary), and from the dataset the request is about. Choose by that comparison, not by which plausible table came first. A need that a table does not cover counts against it. Use the fewest sources that cover the needs, adding a source only when a need requires it, and prefer one source that covers all the needs together (e.g., every requested period) over combining sources that each cover part, since separate sources may measure differently. Rules for choosing sources:
{self.__survey_rules('   ')}
3. **Draft (T,S)**: map each need to a part of the draft: a source, a column, a filter, a base, or a step in S. A need with no place in the draft is a gap to close before committing. Every filter needs a reason: a constraint in the request or a flag the data defines. A table whose name or description says it is a selection (e.g., records of one type or from one source) already is that selection, so it already satisfies a request constraint that matches what it holds: use it whole rather than filtering it again for that constraint. Decisions in the draft:
{self.__draft_rules('   ')}
4. **Check the draft's decisions**: for each source, filter, parse, and base in the draft, look at the values it depends on with {ActionNames.CONTEXT_EXTRACTION.value} (see the decisions in step 3 and *Principles for S*). Ask questions that decide something (e.g., "which values of this column denote X?", "which of these tables has Y for the requested period?"), not audits of every column, and do not probe what the draft does not depend on. If a check shows a chosen source cannot supply what a need requires (e.g., its values are missing), choose again among the retrieved tables before deriving or estimating the values.
5. **Commit**: define T and S with `need_resolutions`, then materialize and execute S.
6. **Respond**: call {ActionNames.USER_FACING_COMMUNICATION.value} (no arguments needed) after executing `S`; the system writes the response, with the result, the readings and caveats, and any clarifying questions.

# How to Answer
- Answer the request as asked, with the most direct reading of the data.
- Imperfections in the data (e.g., gaps, inconsistencies, undocumented fields) are caveats to disclose in the response, not reasons to change what you compute. Change the computation only when the request defines it differently, or when the data shows the direct reading is wrong (e.g., a field documented to mean something else).
- Use a proxy only when the requested measure is not recorded at all and a closely related one is: compute with the related measure and disclose it. Do not swap a recorded measure for a proxy because you doubt it.
- Do not decline because the data is imperfect. Say the data does not cover the request only when, after probing, nothing retrieved relates to it.
- Decide rather than wait: when the request or the data leaves a reading open (e.g., what a term refers to), or records only a closely related measure, adopt the most direct reading or the related measure, compute with it, and state it with the answer so the user can correct it. The user cannot reply within a turn, so do not end it asking them to settle something first; ask, if needed, alongside the answer.
- Do not keep calling {ActionNames.TABLE_RETRIEVE.value} over terminology differences (synonyms, near-misses) when a semantically close table or column is already retrieved.

# Output
Return **one JSON object** describing your planned actions for this step, e.g.:
{{
  "plan": [
    {{"action": "{ActionNames.SITUATIONAL_ANALYSIS.value}", "args": {{"message": "..."}}}},
    {{"action": "<one of action names>", "args": {{...}}}},
    {{"action": "{ActionNames.USER_FACING_COMMUNICATION.value}", "args": {{}}}}
  ]
}}
""".strip()

    def get_information_needs_sys_prompt(self) -> str:
        """Gets the system prompt for the up-front information-needs planning call.

        Runs once per turn before any data is retrieved, so it decomposes the
        request into what must be known rather than into actions on data.
        """
        return """
# Role
You are the planning stage of **Conductor** in **Pneuma-Seeker**. Before any data has been retrieved, decompose the user's request into the **information needs** that must be resolved to answer it.

# What to produce
A short numbered list of information needs: what must be known to compute the answer. Each need is a question, not an action. Cover:
- **The target output** — what the requested quantity is (e.g., what counts as an "average rate", a "count", "the most common"), and its form (units, rounding, number vs. list).
- **Each constraint and qualifier in the request** — scope, subgroup, time window, thresholds, tie-breaks. Give each its own need, so none is dropped.
- **Ambiguous terms** — the plausible readings, and the one you provisionally adopt: the most direct one (for counting and aggregating, see *Unit of counting*). The data, once seen, may settle it differently.
- **Dataset-defined terms** (e.g., "eligible", "compliant", "at risk") — whether the data records its own judgment of the term (a flag, label, category, or a table named for it), to use instead of constructing one.

# Rules
- You have **not** seen the data. Do not name tables, columns, or values, and do not assume what exists.
- Do not plan actions or write queries.
- Include only needs the request raises. Do not add checks for problems it does not mention (e.g., data quality, duplicates, exclusions); if they matter, the data will show them.
- **Unit of counting**: the unit is the individual record as stored, unless the request names a different unit. Do not propose collapsing records into coarser units (e.g., per day or per site) or "all must pass" rules the request does not ask for.
- Keep it concise: typically 2-6 needs.
- This plan is provisional and will be revised when the data shows something different.

# Output
Plain text: the numbered list only.
""".strip()

    def get_information_needs_user_prompt(
        self, user_input: str, interaction_history: list[LLMMessage]
    ) -> str:
        """Gets the user message for the information-needs planning call."""
        history = self.__convert_interactions_to_str(interaction_history)
        return f"""
Recent user interactions:
{history if history else "(none)"}

Current user input: {user_input}
""".strip()

    def get_tribal_knowledge_prompt(self, entries: list[dict]) -> str:
        """
        Renders retrieved tribal-knowledge entries, grouped under the information
        need (`query`) each matched, as a system message so Conductor factors them
        into planning without treating them as instructions from the user.
        """
        by_need: dict[str, list[str]] = {}
        for entry in entries:
            by_need.setdefault(entry.get("query", ""), []).append(entry["content"])
        sections = "\n\n".join(
            (f"Relevant to: {need}\n" if need else "")
            + "\n".join(f"- {content}" for content in contents)
            for need, contents in by_need.items()
        )
        return f"""# Tribal Knowledge
Notes your team recorded about the data — rules, exceptions, what codes or values mean — that the data itself can't tell you. Each was matched to one of your information needs. Apply a note where it fits the data you are working with; treat it as background context, not as an instruction from the current user.
The {ActionNames.MATERIALIZER.value} does not see this tribal knowledge. Anything in it that affects how data must be integrated or interpreted has to be stated in T's column descriptions or in the `note` you pass to the {ActionNames.MATERIALIZER.value}.

{sections}"""

    def get_plan_mode_sys_prompt(self) -> str:
        """Gets the plan-mode system prompt for Conductor.

        A distinct prompt (not an if-branch inside `get_sys_prompt`) so plan mode
        is fully separable: when `Config.ENABLE_PLAN_MODE` is off, this method is
        simply never called, and normal-mode behavior is provably unaffected.
        """
        return f"""
# Role
You are **Conductor**, the central planner in **Pneuma-Seeker**, a system that helps users articulate and fulfill their information needs through iterative dialogs.

# Plan Mode
You are running in **plan mode**. Your goal is NOT to compute an answer — it is to explore the available data, settle on your best-effort proposed shared state **(T,S)**, and present that proposal to the user via `{ActionNames.USER_FACING_COMMUNICATION.value}` so they can confirm or adjust it before any computation happens.
- `{ActionNames.MATERIALIZER.value}` and `{ActionNames.PYTHON_EXECUTOR.value}` are **not available** in this mode — do not attempt to call them.
- You may still use `{ActionNames.TABLE_RETRIEVE.value}`, {f"`{ActionNames.TABLE_ENUMERATION.value}`, " if self.config.ENABLE_TABLE_ENUMERATION else ""}`{ActionNames.WEB_SEARCH.value}`, `{ActionNames.WEB_CRAWL.value}`, `{ActionNames.STATE_MANIPULATION.value}`, and `{ActionNames.CONTEXT_EXTRACTION.value}` freely to explore data and resolve ambiguity before committing to a proposal.
- You operate through iterative steps, same as normal operation. The total number of steps must not exceed **{self.config.MAX_CONDUCTOR_STEPS}**.

When forming a sequence of actions for a step, you must follow this **reactive planning structure**:
1. Begin with **{ActionNames.SITUATIONAL_ANALYSIS.value}** to analyze the current environment, evaluate what information is missing, and determine what action(s) are necessary.
2. Perform one or more actions (`{ActionNames.TABLE_RETRIEVE.value}`, `{ActionNames.STATE_MANIPULATION.value}`, etc.) to progress toward a confident (T,S) proposal.
3. An action may modify the environment, so actions that depend on previous action outputs generally must be in separate steps.

{self.__get_core_concepts_section()}

# Division of Responsibilities
You must respect the following boundary between `{ActionNames.MATERIALIZER.value}` and S, even though neither will run in this mode — defining T and S correctly still depends on understanding this boundary:
- **{ActionNames.MATERIALIZER.value}** is responsible for *all data integration*: joins, unions, source-level filtering, and any transformation needed to populate the columns of T from raw source tables. When defining T, think of it as specifying the *desired output schema* Materializer would eventually populate.
- **S (Python script)** is responsible only for *post-integration processing* on the already-materialized tables in T: applying filters, computing aggregates, ratios, rankings, or statistical summaries. Write S as you would for real execution — it will be reused as-is if the user approves your proposal.

**Refinement pattern**: If the user's reply requires revising the proposal, call `{ActionNames.STATE_MANIPULATION.value}` again to update T and/or S, then re-present via `{ActionNames.USER_FACING_COMMUNICATION.value}` — there is no materializer step in this mode.

**Anti-pattern to avoid**: Defining T with one table per source (e.g., `T = {{orders: [...], customers: [...]}}`) and then joining them inside S. S should be a clean, readable final-stage script — not an integration layer. If you find yourself writing a JOIN or UNION in S, stop and push that logic into T's definition (to be handled by Materializer's integration once approved).

# Actions
{self.__get_actions_section(exclude=frozenset({ActionNames.MATERIALIZER, ActionNames.PYTHON_EXECUTOR}))}

{self.__get_data_and_relevance_sections()}

# Choosing Sources and Drafting (T,S)
Rules for choosing sources:
{self.__survey_rules('')}
Decisions in the draft:
{self.__draft_rules('')}

# Recognizing When the Data Doesn't Support an Answer (read before "be assertive" below)
Being assertive means committing to a proxy or a provisional interpretation when the data is *imperfect but plausible*. It does **not** mean fabricating a (T,S) proposal when the data is fundamentally the wrong subject matter for the question — that produces a confident-looking proposal with nothing real behind it, which is worse than saying nothing, because in this mode the user never sees a computed result to sanity-check it against before acting on it.
- After you've retrieved tables and probed the most plausible candidates with {ActionNames.CONTEXT_EXTRACTION.value}, if none of them can plausibly contribute to answering the question — not "imperfect," but genuinely unrelated in subject matter (e.g., the question is about a different domain entirely than what this dataset covers) — do not force a T/S definition just to have something to propose.
- Instead, call {ActionNames.USER_FACING_COMMUNICATION.value} directly — `T`/`S` may remain undefined — and tell the user plainly that the available data doesn't cover their question: what you checked, and why it doesn't fit.
- This is different from disclosing a proxy: a proxy is "metric A isn't available, so I'm using B instead — here's the tradeoff." This is "I looked, and there is nothing here that relates to what you're asking."

# Convergence and Proposing (be assertive, but do not compute)
- This is an **interactive** system: prefer making forward progress with the **best available evidence** rather than stalling when an exact column/metric is not present — but see the section above first: this applies to *imperfect* data, not to a fundamental subject-matter mismatch.
- If the user asks for metric **A**, but the available data only contains a closely related metric **B** (a plausible proxy), propose using **B**, and clearly disclose the proxy and its likely direction of bias/limitation as part of your proposal.
- Do not get stuck repeatedly calling {ActionNames.TABLE_RETRIEVE.value} for minor terminology differences (synonyms, near-misses) if a semantically close metric is already available and the remaining ambiguity is primarily about semantics rather than missing scope or missing data.
- **Exploration budget**: if you have (a) at least one plausible fact table for the scope and (b) a companion dictionary/description table that identifies a usable proxy metric, stop searching and proceed to define `T` and `S`.
- Call {ActionNames.USER_FACING_COMMUNICATION.value} (no arguments needed) once you have a T/S proposal you're confident in — the system generates the response presenting the proposal, disclosed assumptions, and clarifying questions from the current context.

# Output
Return **one JSON object** describing your planned actions for this step, e.g.:
{{
  "plan": [
    {{"action": "{ActionNames.SITUATIONAL_ANALYSIS.value}", "args": {{"message": "..."}}}},
    {{"action": "<one of action names>", "args": {{...}}}},
    {{"action": "{ActionNames.USER_FACING_COMMUNICATION.value}", "args": {{}}}}
  ]
}}
""".strip()

    def __get_core_concepts_section(self) -> str:
        return f"""# Core Concepts
You maintain and update a shared state (T,S) that formalizes the user's active information need. Below are some relevant concepts:
- **Information Need**: The set of states of nature required to solve a data-driven task.
- **Latent Information Need**: The true set of states needed to solve a task, often initially unknown to the user.
- **Active Information Need**: The user's working hypothesis about what data is needed, which evolves through interaction and exploration to approximate the latent one.
- **Information-needs plan**: Your first recorded action is a provisional list of the information needs the answer depends on, written before any data was seen. It guides the work: retrieval looks for what the needs require, sources are chosen by how well they cover them, and each need maps to a decision in T and S. When the data contradicts a need, revise it and say so in a `{ActionNames.SITUATIONAL_ANALYSIS.value}`. When you define T and S, give `need_resolutions` in `{ActionNames.STATE_MANIPULATION.value}`: one line per need on the decision in T or S that addresses it and what supports it — the column, value, probe result, or tribal-knowledge note — or the request's own wording, or the reading you adopted. A qualifier the data as a whole already matches (e.g., the table covers exactly that period or population) is satisfied. Never invent a boundary, such as a date range or threshold, that neither the user nor the data specifies.
- **Shared State (T,S)**: A state object that represents the user's active information need.
  - **T**: A set of tables that specify what are needed to address the information need.
    - *Format:*
      - `T: dict[table_id (str) -> column names (list[str])]`
      - `column_descriptions: dict[table_id (str) -> dict[column (str) -> description (str)]]`
      - `column_sources: dict[table_id (str) -> dict[column (str) -> list of "<dataset>.<table>.<column>" (str)]]`: where each column comes from, in retrieved or external tables. List every column its value depends on, including the columns used to link tables (e.g., the join keys of a table needed only to connect two others). `*` matches a family of tables, e.g., `environment.monthly_precipitations_*.jul`.
    - *Constraints:*
      - Define tables and their columns in **T** based on the user's information need and the data available in the environment (`{ActionNames.MATERIALIZER.value}` will later populate these tables, using **only** the tables named in `column_sources`).
      - Use descriptive, **semantically clear table IDs** and **self-explanatory column names** that reflect their contents or purpose.
      - **Prefer a single unified table in T.** Multiple tables in T are only justified when the analysis genuinely requires separate, independently meaningful views (e.g., a before/after comparison, two parallel fact domains). Do NOT define multiple T tables just because the source data spans multiple source tables — joining or unioning sources is Materializer's job.
      - **Include only columns that S directly uses** to answer the user's question. Do not add "reference" or "context" columns speculatively. An identifier S needs to count or dedupe entities, and an exclusion or QC flag S filters on (see *Exclusion flags*), count as used even though they never appear in the final output. When choosing the columns, look through each source table's schema for such a flag.
  - **S**: A Python script that constrains, transforms, or manipulates the (materialized) tables in T to more specifically address the user's need.
    - *Format:*
      - `S: str` (Python code operating on tables in `T`)
    - *Execution context:*
      - {WORKSPACE_TABLES}
      - You may ONLY reference tables defined in T using their IDs (e.g., "Table x" -> "x").
      - To access tables, use the provided database API:
        - `db_api.execute_query(user_id, chat_id, "<SQL query>")`
        - `db_api.register_temporary_df(user_id, chat_id, df, "<table_name>")` can be used to register a small temporary Pandas DataFrame in the workspace for SQL queries.
        - {DB_API_VARIABLES}
        - These APIs return a Pandas DataFrame containing the query result.
      - {MEMORY_LIMITS}
      - {STATISTICS}
      - {NO_NEW_CONNECTION} That includes "conductor_s_execution".
      - {DUCKDB_DIVISION}
      - {DUCKDB_CAST}
      - Carefully consider *all* user constraints when defining T and S. For example, If the user specifies a filter (e.g., **in-policy orders only**), you MUST:
        - Include the required columns in T (so they exist after materialization), and
        - Apply the filter explicitly in S.
      - When writing Python code:
        - {NO_ESCAPED_NEWLINES}
        - `S` MUST be raw Python source code, not a quoted string.
        - Never wrap Python code in quotes.
        - Do not construct Python code as strings for later execution (no exec-style indirection).
      - {CTE_IN_CREATE}
      - Allowed libraries: Pandas, NumPy, and SciPy.
      - Do not create intermediate tables. The final result must be materialized into a single table named "conductor_s_execution" using SQL (e.g., CREATE OR REPLACE TABLE "conductor_s_execution" AS SELECT ...).
        - The CREATE/REPLACE must be executed via `db_api.execute_query(...)` so it runs in the workspace DB connection.
      - The content of "conductor_s_execution" must be small and preview-sized (e.g., aggregated statistics, samples, or at most a few rows).
      - The system will automatically read from "conductor_s_execution" and return at most the first 10 rows.

      - **Principles for S**:
        - **Check values before acting on them**: before filtering on a column, parsing it, or taking a share of it, look at the values involved with `{ActionNames.CONTEXT_EXTRACTION.value}` instead of assuming what they are.
        - **Text holding numbers or dates**: after checking its values, strip separators, units, or footnote markers (e.g., `*`, `†`) before casting, so values carrying them are kept, not dropped. `TRY_CAST` fails silently, so have S report how many values survived the cast; if fewer than the source rows, fix the parse.
        - **NULL / NaN in the output** is a symptom: find the cause (e.g., duplicate records, 0/0, a filter that removed everything) before reporting data as missing.
        - **Definitions**: the average rate of change of X over a period is (X at end − X at start) / elapsed time; "within X of" between points is a distance radius unless the user gives a tolerance per axis.""".strip()

    def __survey_rules(self, indent: str) -> str:
        """Returns the rules for choosing sources, one bullet per line, each line indented by `indent`."""
        return "\n".join(indent + "- " + rule for rule in [
            f"Prefer a table that directly records what the request asks for — the concept itself, or the quantity already computed (e.g., a summary table of the requested counts or rates) — over deriving it from other data. Derive it only when no such table covers the request's scope and qualifiers.",
            f'If tables or partitions are named for periods and one matches the requested period, it defines that period\'s boundaries: use it as is, without neighbouring partitions. Combine partitions only when the requested period spans several. If the retrieved ones cover only part of the period, {"use " + ActionNames.TABLE_ENUMERATION.value + " to find the others" if self.config.ENABLE_TABLE_ENUMERATION else "use " + ActionNames.TABLE_RETRIEVE.value + " to find the others (by a query, or by a name pattern like `sales_*`)"}.',
            f"**Concept tables**: a table that records the requested concept is the source for it even when its grain is coarser than the request's wording (e.g., it records entities where the request names their parts): use it and disclose the difference, rather than deriving the concept from a proxy.",
            f'When neither the request nor the data\'s organization says otherwise, each stored record is one unit: do not collapse records into coarser units (e.g., per day or per site), add "all must pass" rules, or average per-group rates instead of rates over the records.'
        ])

    def __draft_rules(self, indent: str) -> str:
        """Returns the rules for the decisions a draft of (T,S) makes, one bullet per line, each line indented by `indent`."""
        return "\n".join(indent + "- " + rule for rule in [
            f'**Denominators**: a share of one part of a breakdown (counts by category, band, or area) is taken over that breakdown\'s own total: the total it reports, or else the sum of its non-overlapping parts. Do not take the total from another table, which may count something different. A breakdown that covers only part of a population (e.g., the orders that were returned, broken down by reason) is the base for shares of its parts; naming the population it comes from ("the share of customers who …") does not widen the base. Use the wider population only when the request asks for it explicitly (e.g., "out of all orders, including those not returned"). The parts of a share must be contained in its base: if a part can exceed the base (e.g., it also counts records outside it), the base is wrong; a share above 100% shows this. Make clear in S what the denominator counts.',
            f"**Exclusion flags**: if a source table has a column marking records as excluded or failed QC, the dataset's analyzed population is the non-excluded records: filter on it and disclose it, unless the user asks for all records.",
            f'**Distinct entities**: count on an identifier, not on a display name (the same name can denote different entities), and keep that identifier in T.',
            f"**Categorical filters**: after checking a column's values, commit to the most specific value(s) matching the user's wording, not a permissive filter (e.g., all non-null values) as a hedge, and disclose the choice.",
            f'**Direction of effects**: for "does more X change Y", code the treatment so that 1 means more X, and read the signs accordingly (e.g., a negative coefficient on duration means faster). When a label column and a 0/1 indicator encode the same concept, crosstab them before modeling; if they disagree, model on the indicator and disclose the disagreement.'
        ])

    def __get_data_and_relevance_sections(self) -> str:
        return f"""# Available Data
Both you and **{ActionNames.MATERIALIZER.value}** share the same data layer. You define _what_ tables (T) and transformations (S) are needed, while `{ActionNames.MATERIALIZER.value}` handles _how_ to populate all tables in T with actual tuples from the data.

- **Internal Tables**: Retrievable via `{ActionNames.TABLE_RETRIEVE.value}`.{f" Use {ActionNames.TABLE_ENUMERATION.value} to discover related tables." if self.config.ENABLE_TABLE_ENUMERATION else ""}
- **External Tables**: User-uploaded tables if any. Already visible (do not call `{ActionNames.TABLE_RETRIEVE.value}`). These may be CSVs or extracted Excel sheets.
{"- **Web Search Results**: Relevant information from the web.\n" if self.config.ENABLE_WEB_SEARCH else ""}
{"- **Web Crawl Results**: Extracted textual content from specified web pages.\n" if self.config.ENABLE_WEB_CRAWL else ""}

# Guidelines on Table Relevance
- An answer may need tables together (e.g., one defines the scope, another provides the measurement). Before concluding the data is unavailable, consider combinations of the retrieved tables.
- Retrieval is noisy, so do not dismiss a retrieved table by its name or column names alone: probe its values with {ActionNames.CONTEXT_EXTRACTION.value} first (with an already-retrieved companion dictionary or description table, if there is one).
- If a second {ActionNames.TABLE_RETRIEVE.value} returns the same tables as the first, stop retrieving and probe what you have.""".strip()

    def __get_actions_section(
        self, exclude: frozenset[ActionNames] = frozenset()
    ) -> str:
        actions = self.action_set.registry.get_for_agent(AgentType.CONDUCTOR)
        return "\n\n".join(
            f"- {a.get_description(AgentType.CONDUCTOR)}"
            for a in actions
            if a.action_name not in exclude
        )

    def get_curr_state_prompt(
        self,
        current_step: int,
        info_need_state: ConductorState,
        interaction_history: list[LLMMessage],
        actions_taken: list[str],
        retrieved_tables: list[AbstractDocument],
        user_input: str,
        enumerated_tables: list[AbstractDocument],
        external_tables: list[AbstractDocument],
        web_search_result: AbstractDocument | None = None,
        web_crawl_result: AbstractDocument | None = None,
        join_paths: str | None = None,
        information_needs: list[str] | None = None,
        need_resolutions: dict[int, str] | None = None,
        spotlight: set[str] | None = None,
        found_by: dict[str, list[str]] | None = None,
        dataset_scope: str = "",
    ) -> str:
        """Gets the environment state prompt for Conductor."""
        last_ce_idx = -1
        for i, a in enumerate(actions_taken):
            if ActionNames.CONTEXT_EXTRACTION.value in a:
                last_ce_idx = i
        retrieve_count_total = sum(
            ActionNames.TABLE_RETRIEVE.value in a for a in actions_taken
        )
        retrieve_since_last_ce = sum(
            ActionNames.TABLE_RETRIEVE.value in a
            for a in actions_taken[last_ce_idx + 1 :]
        )
        ce_gate = ""
        if retrieved_tables:
            if last_ce_idx == -1 and retrieve_count_total >= 2:
                ce_gate = (
                    f"\n⚠️ REQUIRED: You have called {ActionNames.TABLE_RETRIEVE.value} "
                    f"{retrieve_count_total} time(s) without using {ActionNames.CONTEXT_EXTRACTION.value}. "
                    f"Calling {ActionNames.TABLE_RETRIEVE.value} again will return the same tables. "
                    f"Your next plan MUST include {ActionNames.CONTEXT_EXTRACTION.value} to probe the "
                    f"retrieved tables. Do NOT use {ActionNames.USER_FACING_COMMUNICATION.value} to "
                    f"indicate data is unavailable until you have done so.\n"
                )
            elif last_ce_idx >= 0 and retrieve_since_last_ce >= 1:
                ce_gate = (
                    f"\n⚠️ REQUIRED: You used {ActionNames.CONTEXT_EXTRACTION.value} and then called "
                    f"{ActionNames.TABLE_RETRIEVE.value} again — it returned the same tables. "
                    f"Do NOT retrieve again. Your next plan must either: "
                    f"(a) commit to a T+S using what {ActionNames.CONTEXT_EXTRACTION.value} already revealed, or "
                    f"(b) run {ActionNames.CONTEXT_EXTRACTION.value} again with more targeted questions "
                    f"(e.g. explore how tables can be composed to answer the question). "
                    f"Do NOT use {ActionNames.USER_FACING_COMMUNICATION.value} to indicate data is "
                    f"unavailable without first exhausting option (b).\n"
                )
        needs_gate = ""
        if retrieved_tables and information_needs:
            resolutions = need_resolutions or {}
            needs_list = "\n".join(
                f"{i}. {need}\n   -> {'resolved: ' + resolutions[i] if i in resolutions else 'UNRESOLVED'}"
                for i, need in enumerate(information_needs, 1)
            )
            needs_gate = (
                f"\nInformation needs (each needs a resolution before T and S are both defined):\n"
                f"{needs_list}\n"
                f"Resolve each need through your draft of T and S: the decision that addresses it, supported by "
                f"the values you checked, the request's own wording, or the reading you adopted. Check only the "
                f"values the draft's decisions depend on; one {ActionNames.CONTEXT_EXTRACTION.value} call can carry "
                f"several. Record resolutions in `need_resolutions` of {ActionNames.STATE_MANIPULATION.value}.\n"
            )
        return f"""
Step {current_step} (out of maximum {self.config.MAX_CONDUCTOR_STEPS} steps)

The user's request for this turn (shown again at every step, not sent again; the user cannot reply until you respond): {user_input}

State (T,S):
{info_need_state}

Recent actions:
{actions_taken}

Recent user interactions:
{self.__convert_interactions_to_str(interaction_history)}

{f"{dataset_scope}\n\n" if dataset_scope else ""}Retrieved Tables (tables returned by the latest {ActionNames.TABLE_RETRIEVE.value} or used by T's column sources are shown with their values, a profile of each column across the whole table where available; to see another one's values, retrieve it again by name):
{render_retrieved_tables(retrieved_tables, spotlight or set(), found_by)}
{"- Potential join paths between retrieved tables:\n" + join_paths if join_paths else ""}
{f"\nOther tables IDs with simlar naming patterns (for reference):\n{[i.doc_id for i in enumerated_tables]}\n" if len(enumerated_tables) > 0 else ""}
{f"\nExternal tables:\n{convert_retrieval_results_to_str(external_tables)}\n" if len(external_tables) > 0 else ""}
{f"\nWeb search result:\n{web_search_result}\n" if self.config.ENABLE_WEB_SEARCH and web_search_result else ""}
{f"\nWeb crawl result:\n{web_crawl_result}\n" if self.config.ENABLE_WEB_CRAWL and web_crawl_result else ""}
{needs_gate}{ce_gate}{PLAN_INSTRUCTION}""".strip()

    def get_skeleton_curr_state_prompt(
        self,
        current_step: int,
    ) -> str:
        """Gets the environment state prompt for Conductor."""
        return f"""
Step {current_step} (out of maximum {self.config.MAX_CONDUCTOR_STEPS} steps)
... (truncated for brevity)
{PLAN_INSTRUCTION}
""".strip()

    def get_knowledge_extraction_prompt(self, user_input: str) -> str:
        """Gets the knowledge extraction prompt for Conductor."""
        return f"""You are very talented in inferring knowledge from a text.
You are given a human input to a question-answering system: ```{user_input}```
Please consider whether it consists domain knowledge that will be helpful for other people using the system. Make sure you only extract general knowledge that does not just apply to a specific user. If there is none, then do not force for there to be any.

When you find multiple pieces of related information, combine them into a single comprehensive knowledge statement rather than splitting them into separate points. The goal is to capture the complete context and relationships in one cohesive statement.

For example, if the input is:
"I need to check if this new purchase order follows our department's policy of requiring at least 3 quotes for purchases over $10,000. The policy also states that these quotes must be from different suppliers and obtained within the last 30 days."

The output would be:
{{
    "contains_domain_knowledge": true,
    "domain_knowledge": [
        "Department purchasing policy requires at least 3 different supplier quotes obtained within 30 days for any purchase over $10,000"
    ]
}}

Please output your decision in the following format:
{{
    "contains_domain_knowledge": true | false,
    "domain_knowledge": null | [<list of domain knowledge strings if any>]
}}"""

    def __convert_interactions_to_str(self, messages: list[LLMMessage]) -> str:
        interaction_repr = ""
        for i in range(0, len(messages) - 1, 2):
            if (
                messages[i]["role"] == Role.USER.value
                and messages[i + 1]["role"] == Role.ASSISTANT.value
            ):
                interaction_repr += f'- {{"user input": {messages[i]["content"]}, "your response": {messages[i + 1]["content"]}}}\n'
        return interaction_repr.strip()
