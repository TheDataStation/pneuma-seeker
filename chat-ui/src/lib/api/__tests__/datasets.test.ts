import {
  getDatasetDescription,
  updateDatasetDescription,
  listDatasetTables,
  queryDatasetTable,
} from "@/lib/api/datasets";

const BASE = "http://localhost:8770/api";

function mockJsonFetch(body: unknown) {
  global.fetch = jest.fn().mockResolvedValue({ ok: true, status: 200, json: jest.fn().mockResolvedValue(body) });
}

beforeEach(() => {
  localStorage.clear();
  jest.clearAllMocks();
});

describe("dataset description", () => {
  it("reads GET /datasets/:name/description", async () => {
    mockJsonFetch({ dataset_name: "sales db", description: "Orders" });
    const result = await getDatasetDescription("sales db");
    expect((global.fetch as jest.Mock).mock.calls[0][0]).toBe(`${BASE}/datasets/sales%20db/description`);
    expect(result.description).toBe("Orders");
  });

  it("writes PUT /datasets/:name/description with the text", async () => {
    mockJsonFetch({ dataset_name: "db1", description: "New" });
    await updateDatasetDescription("db1", "New");
    const [url, options] = (global.fetch as jest.Mock).mock.calls[0];
    expect(url).toBe(`${BASE}/datasets/db1/description`);
    expect(options.method).toBe("PUT");
    expect(options.body).toBe(JSON.stringify({ description: "New" }));
  });
});

describe("dataset table browsing", () => {
  it("lists tables with GET /datasets/:name/tables", async () => {
    mockJsonFetch({ tables: ["a", "b"] });
    const result = await listDatasetTables("db1");
    expect((global.fetch as jest.Mock).mock.calls[0][0]).toBe(`${BASE}/datasets/db1/tables`);
    expect(result.tables).toEqual(["a", "b"]);
  });

  it("pages a table with GET /datasets/:name/query", async () => {
    mockJsonFetch({ rows: [], total_count: 0, columns: [] });
    await queryDatasetTable("db1", "orders", { limit: 10, offset: 20, search: "x" });
    const [url] = (global.fetch as jest.Mock).mock.calls[0];
    expect(url).toContain(`${BASE}/datasets/db1/query?`);
    expect(url).toContain("table_id=orders");
    expect(url).toContain("limit=10");
    expect(url).toContain("offset=20");
    expect(url).toContain("search=x");
  });
});
