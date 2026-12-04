/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        page: "#F8FAFC",
        surface: {
          DEFAULT: "#FFFFFF",
          subtle: "#F8FAFC",
          card: "#FFFFFF",
          muted: "#F1F5F9",
        },
        border: {
          DEFAULT: "#E2E8F0",
          subtle: "#F1F5F9",
          strong: "#CBD5E1",
        },
        brand: {
          DEFAULT: "#1E3A5F",
          dark: "#0F172A",
          accent: "#2563EB",
          subtle: "#EFF6FF",
          border: "#BFDBFE",
          50: "#f0f6fe",
          100: "#dbeafe",
          200: "#bfdbfe",
          300: "#93c5fd",
          400: "#60a5fa",
          500: "#3b82f6",
          600: "#2563eb",
          700: "#1d4ed8",
          800: "#1e3a5f",
          900: "#0f172a",
        },
        status: {
          ready: {
            DEFAULT: "#059669",
            subtle: "#ECFDF5",
            border: "#A7F3D0",
            text: "#065F46",
          },
          warning: {
            DEFAULT: "#D97706",
            subtle: "#FFFBEB",
            border: "#FDE68A",
            text: "#92400E",
          },
          error: {
            DEFAULT: "#E11D48",
            subtle: "#FFF1F2",
            border: "#FECDD3",
            text: "#9F1239",
          },
          info: {
            DEFAULT: "#2563EB",
            subtle: "#EFF6FF",
            border: "#BFDBFE",
            text: "#1E40AF",
          },
        },
        sentiment: {
          positive: {
            DEFAULT: "#059669",
            subtle: "#ECFDF5",
            border: "#A7F3D0",
            text: "#065F46",
          },
          negative: {
            DEFAULT: "#E11D48",
            subtle: "#FFF1F2",
            border: "#FECDD3",
            text: "#9F1239",
          },
          neutral: {
            DEFAULT: "#475569",
            subtle: "#F8FAFC",
            border: "#E2E8F0",
            text: "#334155",
          },
          toxic: {
            DEFAULT: "#D97706",
            subtle: "#FFFBEB",
            border: "#FDE68A",
            text: "#92400E",
          },
        },
      },
      textColor: {
        primary: "#0F172A",
        secondary: "#475569",
        muted: "#94A3B8",
      },
      fontFamily: {
        sans: [
          "Inter",
          "-apple-system",
          "BlinkMacSystemFont",
          "Segoe UI",
          "Roboto",
          "Helvetica Neue",
          "Arial",
          "sans-serif",
        ],
        mono: [
          "JetBrains Mono",
          "ui-monospace",
          "SFMono-Regular",
          "Menlo",
          "Monaco",
          "Consolas",
          "monospace",
        ],
      },
    },
  },
  plugins: [],
}
