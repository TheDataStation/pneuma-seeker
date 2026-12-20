import { render, screen } from "@testing-library/react";
import AdminPanel from "@/components/admin/AdminPanel";
import type { User } from "@/lib/types";

jest.mock("../UsersPanel", () => ({
  __esModule: true,
  default: () => <div data-testid="users-panel">Users Panel</div>,
}));

const adminUser: User = {
  user_id: "u1",
  email: "admin@example.com",
  username: "admin",
  is_admin: true,
  is_active: true,
  datasets: ["*"],
};

beforeEach(() => jest.clearAllMocks());

describe("AdminPanel", () => {
  it("renders the admin panel heading", () => {
    render(<AdminPanel user={adminUser} />);
    expect(screen.getByText("Admin panel")).toBeInTheDocument();
  });

  it("shows the signed-in user's email", () => {
    render(<AdminPanel user={adminUser} />);
    expect(screen.getByText(/admin@example\.com/)).toBeInTheDocument();
  });

  it("renders the users panel", () => {
    render(<AdminPanel user={adminUser} />);
    expect(screen.getByTestId("users-panel")).toBeInTheDocument();
  });

  it("renders a Back to app link", () => {
    render(<AdminPanel user={adminUser} />);
    expect(screen.getByText(/back to app/i)).toBeInTheDocument();
  });
});
