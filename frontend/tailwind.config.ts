import type { Config } from "tailwindcss";

// Natural palette: forest greens, ivory and sand, terracotta only for things that need attention.
const config: Config = {
  content: ["./app/**/*.{ts,tsx}", "./components/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        ink: "#252D29",        // deep charcoal: text
        forest: "#163B32",     // deep forest green: brand
        evergreen: "#102923",  // dark backgrounds
        sage: "#A8BFA5",       // secondary accents
        mint: "#DCEBDD",       // highlights
        leaf: "#DCEBDD",       // older name for mint, kept so existing pages keep working
        paper: "#F6F5EF",      // warm ivory: light background
        sand: "#E8E2D5",       // secondary surfaces
        line: "#DDD8CB",       // borders
        terracotta: "#C87958", // important alerts
      },
      boxShadow: {
        card: "0 12px 32px rgba(16, 41, 35, 0.06)",
      },
      fontFamily: {
        sans: ["Inter", "Segoe UI", "system-ui", "-apple-system", "Roboto", "Helvetica Neue", "Arial", "sans-serif"],
        display: ["Georgia", "Cambria", "Times New Roman", "serif"],
      },
      keyframes: {
        rise: { "0%": { opacity: "0", transform: "translateY(8px) scale(1.01)" }, "100%": { opacity: "1", transform: "none" } },
      },
      animation: { rise: "rise 600ms cubic-bezier(.2,.7,.2,1) both" },
    },
  },
  plugins: [],
};

export default config;
