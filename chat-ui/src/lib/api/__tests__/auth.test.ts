import {
  login,
  logout,
  getCurrentUser,
  updateMe,
  changePassword,
  listUsers,
  updateUser,
  deleteUser,
} from "@/lib/api/auth";
import { request } from "@/lib/api/base";

jest.mock("../base", () => {
  const ActualApiError = class ApiError extends Error {
    status: number;
    constructor(status: number, msg: string) { super(msg); this.status = status; }
  };
  return {
    request: jest.fn(),
    getStoredToken: jest.fn(() => null),
    ApiError: ActualApiError,
  };
});

const mockRequest = request as jest.MockedFunction<typeof request>;

beforeEach(() => {
  localStorage.clear();
  jest.clearAllMocks();
});

// ---------------------------------------------------------------------------
// login
// ---------------------------------------------------------------------------

describe("login", () => {
  it("calls POST /auth/login with the correct payload", async () => {
    mockRequest.mockResolvedValue({ access_token: "tok", token_type: "bearer", expires_at: "" } as never);
    await login({ email: "a@b.com", password: "pass" });
    expect(mockRequest).toHaveBeenCalledWith("/auth/login", {
      method: "POST",
      body: JSON.stringify({ email: "a@b.com", password: "pass" }),
    });
  });

  it("stores the access token in localStorage", async () => {
    mockRequest.mockResolvedValue({ access_token: "mytoken", token_type: "bearer", expires_at: "" } as never);
    await login({ email: "a@b.com", password: "pass" });
    expect(localStorage.getItem("token")).toBe("mytoken");
  });

  it("returns the token response", async () => {
    const tokenResp = { access_token: "t", token_type: "bearer", expires_at: "2099-01-01" };
    mockRequest.mockResolvedValue(tokenResp as never);
    const result = await login({ email: "a@b.com", password: "pass" });
    expect(result).toEqual(tokenResp);
  });
});

// ---------------------------------------------------------------------------
// logout
// ---------------------------------------------------------------------------

describe("logout", () => {
  it("calls POST /auth/logout", async () => {
    mockRequest.mockResolvedValue({ status: "ok" } as never);
    await logout();
    expect(mockRequest).toHaveBeenCalledWith("/auth/logout", { method: "POST" }, undefined);
  });

  it("removes the token from localStorage", async () => {
    localStorage.setItem("token", "tok");
    mockRequest.mockResolvedValue({ status: "ok" } as never);
    await logout();
    expect(localStorage.getItem("token")).toBeNull();
  });
});

// ---------------------------------------------------------------------------
// getCurrentUser
// ---------------------------------------------------------------------------

describe("getCurrentUser", () => {
  it("calls GET /auth/me", async () => {
    mockRequest.mockResolvedValue({} as never);
    await getCurrentUser();
    expect(mockRequest).toHaveBeenCalledWith("/auth/me", { method: "GET" }, undefined);
  });
});

// ---------------------------------------------------------------------------
// User admin
// ---------------------------------------------------------------------------

describe("listUsers", () => {
  it("calls GET /auth/users", async () => {
    mockRequest.mockResolvedValue([] as never);
    await listUsers();
    expect(mockRequest).toHaveBeenCalledWith("/auth/users", { method: "GET" }, undefined);
  });
});

describe("updateUser", () => {
  it("calls PATCH /auth/users/:id with the patch payload", async () => {
    mockRequest.mockResolvedValue({} as never);
    await updateUser("u1", { username: "newname" });
    expect(mockRequest).toHaveBeenCalledWith("/auth/users/u1", {
      method: "PATCH",
      body: JSON.stringify({ username: "newname" }),
    }, undefined);
  });
});

describe("deleteUser", () => {
  it("calls DELETE /auth/users/:id", async () => {
    mockRequest.mockResolvedValue({} as never);
    await deleteUser("u1");
    expect(mockRequest).toHaveBeenCalledWith("/auth/users/u1", { method: "DELETE" }, undefined);
  });
});

// ---------------------------------------------------------------------------
// updateMe
// ---------------------------------------------------------------------------

describe("updateMe", () => {
  it("calls PATCH /auth/me with the update payload", async () => {
    mockRequest.mockResolvedValue({} as never);
    await updateMe({ username: "newname" });
    expect(mockRequest).toHaveBeenCalledWith(
      "/auth/me",
      { method: "PATCH", body: JSON.stringify({ username: "newname" }) },
      undefined,
    );
  });

  it("returns the updated user", async () => {
    const updatedUser = { user_id: "u1", username: "newname", email: "a@b.com", is_admin: false, is_active: true, datasets: [] };
    mockRequest.mockResolvedValue(updatedUser as never);
    const result = await updateMe({ username: "newname" });
    expect(result).toEqual(updatedUser);
  });

  it("forwards an explicit token", async () => {
    mockRequest.mockResolvedValue({} as never);
    await updateMe({ username: "x" }, "tok123");
    expect(mockRequest).toHaveBeenCalledWith(
      "/auth/me",
      expect.any(Object),
      "tok123",
    );
  });
});

// ---------------------------------------------------------------------------
// changePassword
// ---------------------------------------------------------------------------

describe("changePassword", () => {
  it("calls POST /auth/me/change-password with the password payload", async () => {
    mockRequest.mockResolvedValue({ status: "ok" } as never);
    await changePassword({ current_password: "old", new_password: "new" });
    expect(mockRequest).toHaveBeenCalledWith(
      "/auth/me/change-password",
      { method: "POST", body: JSON.stringify({ current_password: "old", new_password: "new" }) },
      undefined,
    );
  });

  it("returns the status response", async () => {
    mockRequest.mockResolvedValue({ status: "ok" } as never);
    const result = await changePassword({ current_password: "old", new_password: "new" });
    expect(result).toEqual({ status: "ok" });
  });

  it("forwards an explicit token", async () => {
    mockRequest.mockResolvedValue({ status: "ok" } as never);
    await changePassword({ current_password: "old", new_password: "new" }, "tok456");
    expect(mockRequest).toHaveBeenCalledWith(
      "/auth/me/change-password",
      expect.any(Object),
      "tok456",
    );
  });
});
