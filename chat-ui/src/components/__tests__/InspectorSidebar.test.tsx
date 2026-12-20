import { render, screen, fireEvent } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

// Stub TableExplorerModal so InspectorSidebar tests don't need to deal with
// its internal queryTable fetch. Tests for modal behaviour live in
// TableExplorerModal.test.tsx.
jest.mock("../TableExplorerModal", () => ({
  TableExplorerModal: ({
    tableName,
    onClose,
  }: {
    tableName: string;
    onClose: () => void;
  }) => (
    <div data-testid="table-explorer-modal">
      <span>{tableName}</span>
      <button onClick={onClose}>Close Explorer</button>
    </div>
  ),
}));

import {
  InspectorSidebar,
  hasSidebarContent,
} from "@/components/InspectorSidebar";
import type { ChatStateResponse, TableRow } from "@/lib/types";


// ---------------------------------------------------------------------------
// hasSidebarContent (pure function)
// ---------------------------------------------------------------------------

describe("hasSidebarContent", () => {
  it("returns false for null", () => {
    expect(hasSidebarContent(null)).toBe(false);
  });

  it("returns false when all sections are empty", () => {
    expect(
      hasSidebarContent({ retrieved_tables: {}, prov_steps: [], state: {} }),
    ).toBe(false);
  });

  it("returns true when retrieved_tables is non-empty", () => {
    expect(
      hasSidebarContent({
        retrieved_tables: { t1: [] },
        prov_steps: [],
        state: {},
      }),
    ).toBe(true);
  });

  it("returns true when prov_steps is non-empty", () => {
    expect(
      hasSidebarContent({
        retrieved_tables: {},
        prov_steps: ["step1"],
        state: {},
      }),
    ).toBe(true);
  });

  it("returns true when state has target views (T)", () => {
    expect(
      hasSidebarContent({
        retrieved_tables: {},
        prov_steps: [],
        state: { T: { view1: [] } },
      }),
    ).toBe(true);
  });

  it("returns true when state has a script (S)", () => {
    expect(
      hasSidebarContent({
        retrieved_tables: {},
        prov_steps: [],
        state: { S: "print('x')" },
      }),
    ).toBe(true);
  });
});

// ---------------------------------------------------------------------------
// InspectorSidebar component
// ---------------------------------------------------------------------------

const mockSidebar: ChatStateResponse = {
  retrieved_tables: { users: [{ id: 1, name: "Alice" }] as TableRow[] },
  prov_steps: ["# conductor: probe\nSELECT count(*) FROM orders"],
  state: {
    S: "print('hello')",
    T: { output: [{ col: "val" }] as TableRow[] },
    is_T_materialized: true,
  },
};

const defaultProps = {
  activeChatId: "chat-1",
  sidebar: mockSidebar,
  tableIndex: 0,
  provIndex: 0,
  executionResult: [] as TableRow[],
  queryInput: "",
  queryResult: [] as TableRow[],
  sidebarStatus: "Live",
  updateChatState: jest.fn(),
  onExecute: jest.fn(),
  onTableDownload: jest.fn(),
};

beforeEach(() => {
  jest.clearAllMocks();
});

describe("InspectorSidebar – step rendering", () => {
  it("renders the Analysis Pipeline heading", () => {
    render(<InspectorSidebar {...defaultProps} />);
    expect(screen.getByText("Analysis Pipeline")).toBeInTheDocument();
  });

  it("renders all three step section headers", () => {
    render(<InspectorSidebar {...defaultProps} />);
    expect(screen.getByText("Retrieve Tables")).toBeInTheDocument();
    expect(screen.getByText("Materialize Views")).toBeInTheDocument();
    expect(screen.getByText("Execute Script")).toBeInTheDocument();
  });

  it("returns null when sidebar has no content", () => {
    const { container } = render(
      <InspectorSidebar
        {...defaultProps}
        sidebar={{ retrieved_tables: {}, prov_steps: [], state: {} }}
      />,
    );
    expect(container.firstChild).toBeNull();
  });

  it("does not render Retrieve Tables step when retrieved_tables is empty", () => {
    render(
      <InspectorSidebar
        {...defaultProps}
        sidebar={{ ...mockSidebar, retrieved_tables: {} }}
      />,
    );
    expect(screen.queryByText("Retrieve Tables")).not.toBeInTheDocument();
  });
});

// Regression: ChatApp renders <InspectorSidebar key={activeChatId} .../>.
// Without that key, switching chats reuses the same component instance, and
// local useState seeded from the sidebar prop (expandedSections, etc.) only
// reads its initial value on first mount, so a previous chat's state kept
// showing for a completely different chat. These tests simulate exactly what changing `key` does
// (React unmounts the old instance and mounts a fresh one) via RTL's
// `rerender` with a different `key` prop between renders.
describe("InspectorSidebar – state does not leak across chats (remount via key)", () => {
  it("resets expanded accordion sections after switching chats", async () => {
    const user = userEvent.setup();
    const sidebarA: ChatStateResponse = { ...mockSidebar };
    const sidebarB: ChatStateResponse = { ...mockSidebar };

    const { rerender } = render(
      <InspectorSidebar
        key="chat-a"
        {...defaultProps}
        activeChatId="chat-a"
        sidebar={sidebarA}
      />,
    );
    await user.click(screen.getByText("Execute Script"));
    expect(screen.getByText("print('hello')")).toBeInTheDocument();

    rerender(
      <InspectorSidebar
        key="chat-b"
        {...defaultProps}
        activeChatId="chat-b"
        sidebar={sidebarB}
      />,
    );

    expect(screen.queryByText("print('hello')")).not.toBeInTheDocument();
  });
});

describe("InspectorSidebar – step hints", () => {
  it("shows a help ('?') button for each step", () => {
    render(<InspectorSidebar {...defaultProps} />);
    expect(
      screen.getAllByRole("button", { name: /what does this step do/i }),
    ).toHaveLength(3);
  });

  it("shows the Retrieve Tables hint on hover", () => {
    render(<InspectorSidebar {...defaultProps} />);
    const buttons = screen.getAllByRole("button", {
      name: /what does this step do/i,
    });
    fireEvent.mouseEnter(buttons[0]);
    expect(
      screen.getByText(/searches your dataset/i),
    ).toBeInTheDocument();
  });

  it("shows the Materialize Views hint on hover", () => {
    render(<InspectorSidebar {...defaultProps} />);
    const buttons = screen.getAllByRole("button", {
      name: /what does this step do/i,
    });
    fireEvent.mouseEnter(buttons[1]);
    expect(screen.getByText(/builds views/i)).toBeInTheDocument();
  });

  it("shows the Execute Script hint on hover", () => {
    render(<InspectorSidebar {...defaultProps} />);
    const buttons = screen.getAllByRole("button", {
      name: /what does this step do/i,
    });
    fireEvent.mouseEnter(buttons[2]);
    expect(
      screen.getByText(/runs the generated analysis script/i),
    ).toBeInTheDocument();
  });

  // Regression guard: the help button lives inside the same header row that
  // toggles the accordion section open/closed on click.
  it("clicking the help button does not expand or collapse the step section", async () => {
    const user = userEvent.setup();
    render(<InspectorSidebar {...defaultProps} />);
    const buttons = screen.getAllByRole("button", {
      name: /what does this step do/i,
    });
    await user.click(buttons[2]); // Execute Script's help button
    expect(screen.queryByText("print('hello')")).not.toBeInTheDocument();
  });
});

describe("InspectorSidebar – section expand/collapse", () => {
  it("section content is collapsed by default", () => {
    render(<InspectorSidebar {...defaultProps} />);
    expect(screen.queryByText("print('hello')")).not.toBeInTheDocument();
  });

  it("clicking a section header expands its content", async () => {
    const user = userEvent.setup();
    render(<InspectorSidebar {...defaultProps} />);
    await user.click(screen.getByText("Execute Script"));
    expect(screen.getByText("print('hello')")).toBeInTheDocument();
  });

  it("clicking an expanded section header collapses it again", async () => {
    const user = userEvent.setup();
    render(<InspectorSidebar {...defaultProps} />);
    await user.click(screen.getByText("Execute Script"));
    await user.click(screen.getByText("Execute Script"));
    expect(screen.queryByText("print('hello')")).not.toBeInTheDocument();
  });

  it("expanding Execute Script shows the Execute script button", async () => {
    const user = userEvent.setup();
    render(<InspectorSidebar {...defaultProps} />);
    await user.click(screen.getByText("Execute Script"));
    expect(
      screen.getByRole("button", { name: /execute script/i }),
    ).toBeInTheDocument();
  });

  it("Execute script button calls onExecute when clicked", async () => {
    const onExecute = jest.fn();
    const user = userEvent.setup();
    render(<InspectorSidebar {...defaultProps} onExecute={onExecute} />);
    await user.click(screen.getByText("Execute Script"));
    await user.click(screen.getByRole("button", { name: /execute script/i }));
    expect(onExecute).toHaveBeenCalledTimes(1);
  });

  it("shows execution result table when executionResult is non-empty", async () => {
    const user = userEvent.setup();
    render(
      <InspectorSidebar
        {...defaultProps}
        executionResult={[{ result: "42" }] as TableRow[]}
      />,
    );
    await user.click(screen.getByText("Execute Script"));
    expect(screen.getByText("Execution result")).toBeInTheDocument();
  });

  it("expanding Retrieve Tables shows table content (table name as title)", async () => {
    const user = userEvent.setup();
    render(<InspectorSidebar {...defaultProps} />);
    await user.click(screen.getByText("Retrieve Tables"));
    expect(screen.getByText("users")).toBeInTheDocument();
  });
});

describe("InspectorSidebar – table expand", () => {
  it("shows Expand button in Retrieve Tables section when expanded", async () => {
    const user = userEvent.setup();
    render(<InspectorSidebar {...defaultProps} />);
    await user.click(screen.getByText("Retrieve Tables"));
    expect(screen.getByRole("button", { name: /expand/i })).toBeInTheDocument();
  });

  it("clicking Expand on a retrieved table opens the explorer modal", async () => {
    const user = userEvent.setup();
    render(<InspectorSidebar {...defaultProps} />);
    await user.click(screen.getByText("Retrieve Tables"));
    await user.click(screen.getByRole("button", { name: /expand/i }));
    expect(screen.getByTestId("table-explorer-modal")).toBeInTheDocument();
  });

  it("modal shows the retrieved table name", async () => {
    const user = userEvent.setup();
    render(<InspectorSidebar {...defaultProps} />);
    await user.click(screen.getByText("Retrieve Tables"));
    await user.click(screen.getByRole("button", { name: /expand/i }));
    expect(screen.getByTestId("table-explorer-modal")).toHaveTextContent("users");
  });

  it("modal closes when its onClose callback is invoked", async () => {
    const user = userEvent.setup();
    render(<InspectorSidebar {...defaultProps} />);
    await user.click(screen.getByText("Retrieve Tables"));
    await user.click(screen.getByRole("button", { name: /expand/i }));
    expect(screen.getByTestId("table-explorer-modal")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: /close explorer/i }));
    expect(screen.queryByTestId("table-explorer-modal")).not.toBeInTheDocument();
  });

  it("shows Expand button in Materialize Views when a target view is present", async () => {
    const user = userEvent.setup();
    render(<InspectorSidebar {...defaultProps} />);
    await user.click(screen.getByText("Materialize Views"));
    expect(screen.getByRole("button", { name: /expand/i })).toBeInTheDocument();
  });

  it("does not show Expand button in Execute Script when executionResult is empty", async () => {
    const user = userEvent.setup();
    render(<InspectorSidebar {...defaultProps} executionResult={[]} />);
    await user.click(screen.getByText("Execute Script"));
    expect(screen.queryByRole("button", { name: /expand/i })).not.toBeInTheDocument();
  });

  it("shows Expand button in Execute Script when executionResult has rows", async () => {
    const user = userEvent.setup();
    render(
      <InspectorSidebar
        {...defaultProps}
        executionResult={[{ result: "42" }] as TableRow[]}
      />,
    );
    await user.click(screen.getByText("Execute Script"));
    expect(screen.getByRole("button", { name: /expand/i })).toBeInTheDocument();
  });

  it("clicking Expand on execution result opens modal with 'Execution result' title", async () => {
    const user = userEvent.setup();
    render(
      <InspectorSidebar
        {...defaultProps}
        executionResult={[{ result: "42" }] as TableRow[]}
      />,
    );
    await user.click(screen.getByText("Execute Script"));
    await user.click(screen.getByRole("button", { name: /expand/i }));
    expect(screen.getByTestId("table-explorer-modal")).toHaveTextContent(
      "Execution result",
    );
  });
});

describe("InspectorSidebar – copy script", () => {
  it("shows Copy button when script is present", async () => {
    const user = userEvent.setup();
    render(<InspectorSidebar {...defaultProps} />);
    await user.click(screen.getByText("Execute Script"));
    expect(screen.getByRole("button", { name: /copy/i })).toBeInTheDocument();
  });

  it("calls clipboard.writeText with the script when Copy is clicked", async () => {
    const user = userEvent.setup();
    render(<InspectorSidebar {...defaultProps} />);
    await user.click(screen.getByText("Execute Script"));
    // Spy on jsdom's native clipboard implementation
    const writeText = jest
      .spyOn(navigator.clipboard, "writeText")
      .mockResolvedValue(undefined);
    await user.click(screen.getByRole("button", { name: /copy/i }));
    expect(writeText).toHaveBeenCalledWith("print('hello')");
  });
});

describe("InspectorSidebar – information needs", () => {
  const sidebarWithNeeds: ChatStateResponse = {
    ...mockSidebar,
    state: {
      ...mockSidebar.state,
      information_needs: [
        { number: 1, text: "Monthly revenue", evidence: ["The user said 'per month'"], reading: "Sum of order totals per calendar month" },
        { number: 2, text: "Top region", evidence: [], reading: null },
      ],
    },
  };

  it("counts as sidebar content on its own", () => {
    expect(
      hasSidebarContent({
        retrieved_tables: {},
        prov_steps: [],
        state: { information_needs: sidebarWithNeeds.state.information_needs },
      }),
    ).toBe(true);
  });

  it("lists each need with its reading and evidence", async () => {
    const user = userEvent.setup();
    render(<InspectorSidebar {...defaultProps} sidebar={sidebarWithNeeds} />);
    await user.click(screen.getByText("Information Needs"));
    expect(screen.getByText("Monthly revenue")).toBeInTheDocument();
    expect(screen.getByText("Sum of order totals per calendar month")).toBeInTheDocument();
    expect(screen.getByText("The user said 'per month'")).toBeInTheDocument();
    expect(screen.getByText("Top region")).toBeInTheDocument();
    expect(screen.getByText(/not settled yet/i)).toBeInTheDocument();
  });

  it("is not shown when there are no needs", () => {
    render(<InspectorSidebar {...defaultProps} />);
    expect(screen.queryByText("Information Needs")).not.toBeInTheDocument();
  });
});

describe("InspectorSidebar – preparation steps", () => {
  it("shows each step's code verbatim", async () => {
    const user = userEvent.setup();
    render(<InspectorSidebar {...defaultProps} />);
    await user.click(screen.getByText("Materialize Views"));
    await user.click(screen.getByRole("button", { name: /show preparation steps/i }));
    expect(screen.getByText(/# conductor: probe/)).toBeInTheDocument();
    expect(screen.getByText(/SELECT count\(\*\) FROM orders/)).toBeInTheDocument();
  });
});
