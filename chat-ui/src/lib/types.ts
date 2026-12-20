// src/lib/types.ts
export type ChatRole = "user" | "assistant" | "system";

export interface ChatMessage {
  role: ChatRole;
  content: string;
  thoughts?: string[];
}

export interface ChatRuntime {
  messages: ChatMessage[];
  dataset: string | null;
  isStreaming: boolean;
  status: string;
  sidebar: ChatStateResponse | null;
  sidebarStatus: string;
  tableIndex: number;
  provIndex: number;
  executionResult: TableRow[];
  queryInput: string;
  queryResult: TableRow[];
  isHistoryLoading: boolean;
};

export interface ChatSession {
  id: string;
  title: string;
  lastActive: string;
}

export interface ChatListResponse {
  chats: ChatSession[];
  has_more: boolean;
  next_offset: number | null;
}

export interface User {
  user_id: string;
  email: string;
  username: string;
  is_admin: boolean;
  is_active: boolean;
  /** Dataset names the user may use; ["*"] means every dataset. */
  datasets: string[];
}

export interface TokenResponse {
  access_token: string;
  token_type: string;
  expires_at: string;
}

export interface RegisterRequest {
  email: string;
  password: string;
  username?: string;
}

export interface LoginRequest {
  email: string;
  password: string;
}

export interface UpdateUserRequest {
  username?: string;
  is_active?: boolean;
  is_admin?: boolean;
  datasets?: string[];
}

export interface UpdateMeRequest {
  username?: string;
}

export interface ChangePasswordRequest {
  current_password: string;
  new_password: string;
}

export interface TableRow {
  [key: string]: string | number | boolean | null;
}

export interface ConductorState {
  T?: Record<string, TableRow[]>;
  S?: string | null;
  is_T_materialized?: boolean;
  is_S_executed?: boolean;
  column_descriptions?: Record<string, Record<string, string>>;
  /** Where each column of T comes from: table -> column -> source columns. */
  column_sources?: Record<string, Record<string, string[]>>;
  information_needs?: InformationNeed[];
  [key: string]: unknown;
}

export interface InformationNeed {
  number: number;
  text: string;
  evidence: string[];
  reading: string | null;
}

export interface ChatStateResponse {
  state: ConductorState;
  prov_steps: string[];
  retrieved_tables: Record<string, TableRow[]>;
  /** Each retrieved table's own dataset (they can differ in a multi-dataset chat). */
  retrieved_table_datasets?: Record<string, string>;
  dataset_name?: string | null;
}

export interface ChatStreamEvent {
  sender: "log" | "assistant" | "done";
  text: string;
  time_stamp: number;
}

export interface ChatRequest {
  chat_id: string;
  message: string;
  dataset_name?: string | null;
  /** Retrieves tables from any accessible dataset. */
  multi_dataset?: boolean;
}

/** Dataset-picker value meaning "Multiple datasets" (not a real dataset name). */
export const MULTI_DATASET = "__multiple__";

export interface AccessibleDatasetResponse {
  datasets: string[];
  multi_dataset_enabled?: boolean;
}

export interface DatasetTablesResponse {
  tables: string[];
}

export interface ChatHistoryResponse {
  user_id: string;
  chat_id: string;
  messages: ChatMessage[];
  dataset_name?: string | null;
}

export interface TableQueryResponse {
  rows: TableRow[];
  total_count: number;
  columns: string[];
}

/** What a dataset is about; one per dataset. */
export interface DatasetDescription {
  dataset_name: string;
  description: string;
}

/** Connector a dataset is read through. */
export type ConnectorType = "parquet_dir" | "csv_dir" | "duckdb" | "sqlite" | "postgres";

export interface DatasetInfo {
  name: string;
  connector_type: ConnectorType;
  connector_label: string;
  /** Stored under the server's datasets folder (uploaded), so files can be added or deleted. */
  is_local: boolean;
}

export interface DatasetListResponse {
  datasets: DatasetInfo[];
  /** Whether the current user can add, change and remove datasets. */
  can_manage: boolean;
}

export interface ConnectorHealth {
  ok: boolean;
  error: string | null;
  table_count: number;
}

export interface DatasetSourceDetail extends DatasetInfo {
  /** The connector's settings, with secrets (the Postgres password) masked. */
  config: Record<string, unknown>;
  health: ConnectorHealth;
}

export interface UploadedTable {
  name: string;
  rows: number;
  columns: number;
  replaced: boolean;
}

export interface UploadResult {
  dataset_name: string;
  created_dataset: boolean;
  tables: UploadedTable[];
}

export interface UploadLimits {
  max_file_bytes: number;
  accepted: string[];
}
