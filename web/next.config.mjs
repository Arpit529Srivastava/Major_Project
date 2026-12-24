/** The browser calls /api/*; Next forwards it to the FastAPI service (default http://127.0.0.1:8000). */
const API = process.env.API_URL || "http://127.0.0.1:8000";
export default {
  reactStrictMode: true,
  async rewrites() {
    return [{ source: "/api/:path*", destination: `${API}/api/:path*` }];
  },
};
