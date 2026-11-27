import type { Config } from "tailwindcss";

const config: Config = {
  content: ["./app/**/*.{ts,tsx}", "./components/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        ink: "#13231f",
        forest: "#174f3b",
        leaf: "#d8eee0",
        paper: "#f6f7f2",
        line: "#dce4dc",
      },
      boxShadow: {
        card: "0 16px 40px rgba(19, 35, 31, 0.06)",
      },
    },
  },
  plugins: [],
};

export default config;
