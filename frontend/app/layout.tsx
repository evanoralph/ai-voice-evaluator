import type { ReactNode } from "react";
import "./globals.css";

export const metadata = {
  title: "AutoAce AI",
  description: "Voice tone and background noise technical trial",
};

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en">
      <body className="min-h-screen">{children}</body>
    </html>
  );
}
