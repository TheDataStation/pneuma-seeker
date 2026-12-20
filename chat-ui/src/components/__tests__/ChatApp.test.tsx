import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { ChatApp } from "@/components/ChatApp";
import { MULTI_DATASET } from "@/lib/types";

// ---------------------------------------------------------------------------
// Mocks
// ---------------------------------------------------------------------------

const mockReplace = jest.fn();
const mockPush = jest.fn();
// Stable object reference across renders: ChatApp memoizes callbacks off
// `router` via useCallback, so a mock that returns a *new* object literal on
// every call (the previous version of this mock) breaks that memoization and
// causes an effect depending on the memoized callback to re-fire every
// render — an infinite loop once a test drives enough render cycles (e.g.
// typing into the composer) to expose it, rather than just rendering once.
const mockRouter = { replace: mockReplace, push: mockPush };

jest.mock("next/navigation", () => ({
  useRouter: () => mockRouter,
}));

jest.mock("../../lib/api", () => ({
  getCurrentUser: jest.fn(),
  getAccessibleDatasets: jest.fn(),
  getAllChats: jest.fn(),
  getChatHistory: jest.fn(),
  getChatState: jest.fn(),
  streamChat: jest.fn(),
  deleteChat: jest.fn(),
  logout: jest.fn(),
  executeCode: jest.fn(),
  downloadTargetViews: jest.fn(),
  ApiError: class ApiError extends Error {
    status: number;
    constructor(status: number, msg: string) {
      super(msg);
      this.status = status;
    }
  },
}));

jest.mock("../../lib/utils", () => ({
  clearStoredToken: jest.fn(),
  generateUUID: jest.fn(() => "test-uuid"),
  saveBlob: jest.fn(),
  getRelativeTime: jest.fn(() => "just now"),
}));

import {
  getCurrentUser,
  getAccessibleDatasets,
  getAllChats,
  getChatState,
  getChatHistory,
  streamChat,
  ApiError,
} from "@/lib/api";

const mockGetCurrentUser = getCurrentUser as jest.Mock;
const mockGetAccessibleDatasets = getAccessibleDatasets as jest.Mock;
const mockGetAllChats = getAllChats as jest.Mock;
const mockGetChatState = getChatState as jest.Mock;
const mockGetChatHistory = getChatHistory as jest.Mock;
const mockStreamChat = streamChat as jest.Mock;

async function* toAsyncGenerator<T>(items: T[]): AsyncGenerator<T> {
  for (const item of items) {
    yield item;
  }
}

const mockUser = {
  user_id: "u1",
  email: "user@example.com",
  username: "user",
  is_admin: false,
  is_active: true,
  datasets: ["db1"],
};

function setupAuthSuccess() {
  localStorage.setItem("token", "test-token");
  mockGetCurrentUser.mockResolvedValue(mockUser);
  mockGetAccessibleDatasets.mockResolvedValue({ datasets: ["db1"] });
  mockGetAllChats.mockResolvedValue({
    chats: [],
    has_more: false,
    next_offset: null,
  });
  mockGetChatState.mockRejectedValue(new Error("no chat"));
}

beforeEach(() => {
  localStorage.clear();
  jest.clearAllMocks();
  // jsdom doesn't implement scrollTo on elements
  Element.prototype.scrollTo = jest.fn();
});

// ---------------------------------------------------------------------------
// Auth bootstrap
// ---------------------------------------------------------------------------

describe("ChatApp – auth bootstrap", () => {
  it("redirects to login when no token is in localStorage", async () => {
    render(<ChatApp />);
    await waitFor(() => {
      expect(mockReplace).toHaveBeenCalledWith("/login?next=%2F");
    });
  });

  it("shows loading screen while auth is being checked", () => {
    localStorage.setItem("token", "tok");
    mockGetCurrentUser.mockImplementation(() => new Promise(() => {})); // never resolves
    mockGetAccessibleDatasets.mockImplementation(() => new Promise(() => {}));

    render(<ChatApp />);
    expect(screen.getByText(/checking session/i)).toBeInTheDocument();
  });

  it("renders the full app after successful auth", async () => {
    setupAuthSuccess();
    render(<ChatApp />);
    await waitFor(() => {
      expect(screen.getByText("Pneuma-Seeker")).toBeInTheDocument();
    });
  });

  it("renders the dataset selector after auth", async () => {
    setupAuthSuccess();
    render(<ChatApp />);
    await waitFor(() => {
      expect(screen.getByRole("combobox")).toBeInTheDocument();
    });
  });

  it("redirects to login on 401 error during bootstrap", async () => {
    localStorage.setItem("token", "bad-token");
    const err = new ApiError(401, "Unauthorized");
    mockGetCurrentUser.mockRejectedValue(err);
    mockGetAccessibleDatasets.mockRejectedValue(err);

    render(<ChatApp />);
    await waitFor(() => {
      expect(mockReplace).toHaveBeenCalledWith("/login?next=%2F");
    });
  });

  it("redirects to login on non-401 error during bootstrap", async () => {
    localStorage.setItem("token", "tok");
    mockGetCurrentUser.mockRejectedValue(new Error("Server error"));
    mockGetAccessibleDatasets.mockRejectedValue(new Error("Server error"));

    render(<ChatApp />);
    await waitFor(() => {
      expect(mockReplace).toHaveBeenCalledWith("/login?next=%2F");
    });
  });
});

// ---------------------------------------------------------------------------
// Dataset selection
// ---------------------------------------------------------------------------

describe("ChatApp – dataset selection", () => {
  it("selects the first dataset by default when there is only one", async () => {
    setupAuthSuccess();
    render(<ChatApp />);
    await waitFor(() => {
      expect(screen.getByRole("combobox")).toHaveValue("db1");
    });
  });

  it("restores the saved dataset from localStorage for the user", async () => {
    localStorage.setItem("token", "tok");
    localStorage.setItem("selectedDataset:u1", "db2");
    mockGetCurrentUser.mockResolvedValue(mockUser);
    mockGetAccessibleDatasets.mockResolvedValue({ datasets: ["db1", "db2"] });
    mockGetAllChats.mockResolvedValue({
      chats: [],
      has_more: false,
      next_offset: null,
    });
    mockGetChatState.mockRejectedValue(new Error("no chat"));

    render(<ChatApp />);
    await waitFor(() => {
      expect(screen.getByRole("combobox")).toHaveValue("db2");
    });
  });
});

// ---------------------------------------------------------------------------
// Chat list
// ---------------------------------------------------------------------------

describe("ChatApp – chat list", () => {
  it("renders chat sessions in the sidebar", async () => {
    localStorage.setItem("token", "tok");
    mockGetCurrentUser.mockResolvedValue(mockUser);
    mockGetAccessibleDatasets.mockResolvedValue({ datasets: ["db1"] });
    mockGetAllChats.mockResolvedValue({
      chats: [
        {
          id: "c1",
          title: "My first chat",
          lastActive: new Date().toISOString(),
        },
      ],
      has_more: false,
      next_offset: null,
    });
    mockGetChatState.mockRejectedValue(new Error("no chat"));

    render(<ChatApp />);
    await waitFor(() => {
      expect(screen.getByText("My first chat")).toBeInTheDocument();
    });
  });
});

describe("ChatApp – reopening a chat saved without a dataset", () => {
  async function openSavedChat(multiEnabled: boolean, messages: unknown[]) {
    // Selecting a chat checks the viewport width; jsdom has no matchMedia.
    window.matchMedia = jest
      .fn()
      .mockReturnValue({ matches: false }) as unknown as typeof window.matchMedia;
    localStorage.setItem("token", "tok");
    mockGetCurrentUser.mockResolvedValue(mockUser);
    mockGetAccessibleDatasets.mockResolvedValue({
      datasets: ["db1", "db2"],
      multi_dataset_enabled: multiEnabled,
    });
    mockGetAllChats.mockResolvedValue({
      chats: [{ id: "c1", title: "Saved chat", lastActive: new Date().toISOString() }],
      has_more: false,
      next_offset: null,
    });
    mockGetChatState.mockRejectedValue(new Error("no chat"));
    mockGetChatHistory.mockResolvedValue({
      user_id: "u1",
      chat_id: "c1",
      messages,
      dataset_name: "",
    });
    const user = userEvent.setup();
    render(<ChatApp />);
    await user.click(await screen.findByText("Saved chat"));
    await waitFor(() => expect(mockGetChatHistory).toHaveBeenCalledWith("c1"));
  }

  const messages = [
    { role: "user", content: "q" },
    { role: "assistant", content: "a" },
  ];

  it("shows it as 'Multiple datasets' when multi mode is enabled", async () => {
    await openSavedChat(true, messages);
    await waitFor(() => {
      expect(screen.getByRole("combobox")).toHaveValue(MULTI_DATASET);
    });
  });

  it("falls back to a real dataset when multi mode is disabled", async () => {
    await openSavedChat(false, messages);
    await waitFor(() => {
      expect(screen.getByRole("combobox")).toHaveValue("db1");
    });
  });
});

// ---------------------------------------------------------------------------
// Mobile sidebar backdrop stacking
// ---------------------------------------------------------------------------
//
// Regression coverage for a bug where the mobile drawer backdrop rendered
// *above* the sidebar instead of behind it, making the sidebar's text
// illegible. Root cause: .app-shell has `backdrop-filter`, which creates a
// CSS stacking context. A `position:fixed` backdrop that is a *sibling* of
// .app-shell always paints above the (non-positioned) app-shell box,
// regardless of any z-index nested inside it — including the sidebar's
// z-40. The fix moves the backdrop to be a descendant of .app-shell so its
// z-30 is compared directly against the sidebar's z-40 within the same
// stacking context. jsdom doesn't compute real paint order, so this test
// asserts the structural fact that makes the fix correct: the backdrop must
// be nested inside .app-shell, not a sibling of it.
describe("ChatApp – sending", () => {
  beforeEach(() => {
    mockGetChatHistory.mockResolvedValue({
      user_id: "u1",
      chat_id: "test-uuid",
      messages: [],
      dataset_name: "db1",
    });
  });

  async function renderAndOpenComposer() {
    setupAuthSuccess();
    const user = userEvent.setup();
    render(<ChatApp />);
    await waitFor(() => {
      expect(screen.getByRole("combobox")).toHaveValue("db1");
    });
    return user;
  }

  it("sends a client-generated chat id with the message and dataset", async () => {
    mockStreamChat.mockReturnValue(
      toAsyncGenerator([{ sender: "done", text: "done", time_stamp: 0 }]),
    );
    const user = await renderAndOpenComposer();

    await user.type(
      screen.getByPlaceholderText("Ask Pneuma-Seeker..."),
      "what should I look at?",
    );
    await user.click(screen.getByRole("button", { name: /^send$/i }));

    await waitFor(() => {
      expect(mockStreamChat).toHaveBeenCalledWith({
        chat_id: "test-uuid",
        message: "what should I look at?",
        dataset_name: "db1",
      });
    });
  });

  it("sends multi_dataset and no dataset_name when 'Multiple datasets' is selected", async () => {
    setupAuthSuccess();
    mockGetAccessibleDatasets.mockResolvedValue({
      datasets: ["db1", "db2"],
      multi_dataset_enabled: true,
    });
    mockStreamChat.mockReturnValue(
      toAsyncGenerator([{ sender: "done", text: "done", time_stamp: 0 }]),
    );
    const user = userEvent.setup();
    render(<ChatApp />);
    // First login with several datasets defaults to "Multiple datasets".
    await waitFor(() => {
      expect(screen.getByRole("combobox")).toHaveValue(MULTI_DATASET);
    });

    await user.type(
      screen.getByPlaceholderText("Ask Pneuma-Seeker..."),
      "compare fires and air quality",
    );
    await user.click(screen.getByRole("button", { name: /^send$/i }));

    await waitFor(() => {
      expect(mockStreamChat).toHaveBeenCalledWith(
        expect.objectContaining({ multi_dataset: true }),
      );
    });
    expect(mockStreamChat.mock.calls[0][0]).not.toHaveProperty("dataset_name");
  });

  it("restores the user's last dataset choice instead of the default", async () => {
    setupAuthSuccess();
    localStorage.setItem("selectedDataset:u1", "db2");
    mockGetAccessibleDatasets.mockResolvedValue({
      datasets: ["db1", "db2"],
      multi_dataset_enabled: true,
    });
    render(<ChatApp />);
    await waitFor(() => {
      expect(screen.getByRole("combobox")).toHaveValue("db2");
    });
  });

  it("remembers a changed choice for the next session", async () => {
    setupAuthSuccess();
    mockGetAccessibleDatasets.mockResolvedValue({
      datasets: ["db1", "db2"],
      multi_dataset_enabled: true,
    });
    const user = userEvent.setup();
    render(<ChatApp />);
    await waitFor(() => {
      expect(screen.getByRole("combobox")).toHaveValue(MULTI_DATASET);
    });

    await user.selectOptions(screen.getByRole("combobox"), "db1");
    await waitFor(() => {
      expect(localStorage.getItem("selectedDataset:u1")).toBe("db1");
    });
  });

  it("defaults to the first dataset when multi-dataset mode is off", async () => {
    setupAuthSuccess();
    mockGetAccessibleDatasets.mockResolvedValue({ datasets: ["db1", "db2"] });
    render(<ChatApp />);
    await waitFor(() => {
      expect(screen.getByRole("combobox")).toHaveValue("db1");
    });
  });
});

describe("ChatApp – mobile sidebar backdrop stacking", () => {
  it("renders the mobile backdrop inside the app-shell stacking context, not as its sibling", async () => {
    setupAuthSuccess();
    const { container } = render(<ChatApp />);
    await waitFor(() => {
      expect(screen.getByText("Pneuma-Seeker")).toBeInTheDocument();
    });

    const backdrop = container.querySelector(
      '[data-testid="chat-list-backdrop"]',
    );
    expect(backdrop).toBeInTheDocument();
    expect(backdrop?.closest(".app-shell")).not.toBeNull();
  });

  it("does not render the backdrop when the sidebar is closed", async () => {
    setupAuthSuccess();
    const user = userEvent.setup();
    const { container } = render(<ChatApp />);
    await waitFor(() => {
      expect(screen.getByText("Pneuma-Seeker")).toBeInTheDocument();
    });

    await user.click(screen.getByLabelText(/hide chats/i));

    expect(
      container.querySelector('[data-testid="chat-list-backdrop"]'),
    ).not.toBeInTheDocument();
  });

  it("closes the sidebar when the backdrop is clicked", async () => {
    setupAuthSuccess();
    const user = userEvent.setup();
    const { container } = render(<ChatApp />);
    await waitFor(() => {
      expect(screen.getByText("Pneuma-Seeker")).toBeInTheDocument();
    });

    const backdrop = container.querySelector(
      '[data-testid="chat-list-backdrop"]',
    ) as HTMLElement;
    await user.click(backdrop);

    expect(
      container.querySelector('[data-testid="chat-list-backdrop"]'),
    ).not.toBeInTheDocument();
  });
});
