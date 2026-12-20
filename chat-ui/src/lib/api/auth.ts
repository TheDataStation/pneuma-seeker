// src/lib/api/auth.ts
import { getStoredToken, request } from "./base";
import type {
  ChangePasswordRequest,
  LoginRequest,
  RegisterRequest,
  TokenResponse,
  UpdateMeRequest,
  UpdateUserRequest,
  User,
} from "../types";

/* -------------------------------------------------------------------------- */
/* Session                                                                     */
/* -------------------------------------------------------------------------- */

export async function register(payload: RegisterRequest): Promise<User> {
  return request<User>("/auth/register", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export async function login(payload: LoginRequest): Promise<TokenResponse> {
  const data = await request<TokenResponse>("/auth/login", {
    method: "POST",
    body: JSON.stringify(payload),
  });

  if (typeof window !== "undefined" && data.access_token) {
    localStorage.setItem("token", data.access_token);
  }

  return data;
}

export async function logout(token?: string): Promise<{ status: string }> {
  const result = await request<{ status: string }>("/auth/logout", { method: "POST" }, token);
  if (typeof window !== "undefined") {
    localStorage.removeItem("token");
  }
  return result;
}

export async function getCurrentUser(token?: string): Promise<User> {
  return request<User>("/auth/me", { method: "GET" }, token);
}

/* -------------------------------------------------------------------------- */
/* Self-service profile / password                                             */
/* -------------------------------------------------------------------------- */

export async function updateMe(payload: UpdateMeRequest, token?: string): Promise<User> {
  return request<User>("/auth/me", {
    method: "PATCH",
    body: JSON.stringify(payload),
  }, token);
}

export async function changePassword(
  payload: ChangePasswordRequest,
  token?: string,
): Promise<{ status: string }> {
  return request<{ status: string }>("/auth/me/change-password", {
    method: "POST",
    body: JSON.stringify(payload),
  }, token);
}

/* -------------------------------------------------------------------------- */
/* Users (admin)                                                               */
/* -------------------------------------------------------------------------- */

export async function listUsers(token?: string): Promise<User[]> {
  return request<User[]>("/auth/users", { method: "GET" }, token);
}

export async function getUserById(user_id: string, token?: string): Promise<User> {
  return request<User>(`/auth/users/${user_id}`, { method: "GET" }, token);
}

export async function updateUser(
  user_id: string,
  payload: UpdateUserRequest,
  token?: string,
): Promise<User> {
  return request<User>(`/auth/users/${user_id}`, {
    method: "PATCH",
    body: JSON.stringify(payload),
  }, token);
}

export async function deleteUser(
  user_id: string,
  token?: string,
): Promise<{ status: string; message: string }> {
  return request<{ status: string; message: string }>(
    `/auth/users/${user_id}`,
    { method: "DELETE" },
    token,
  );
}

export { getStoredToken };
