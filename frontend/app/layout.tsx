import type { Metadata } from "next";
import { Fira_Code, Fira_Sans } from "next/font/google";
import Header from "@/components/layout/Header";
import "./globals.css";

const firaSans = Fira_Sans({
  variable: "--font-fira-sans",
  weight: ["400", "500", "600", "700"],
  subsets: ["latin", "vietnamese"],
});

const firaCode = Fira_Code({
  variable: "--font-fira-code",
  subsets: ["latin"],
});

export const metadata: Metadata = {
  title: "Peakleball · Video Retrieval",
  description: "Tìm kiếm khoảnh khắc trong video bằng văn bản, hình ảnh và chuỗi sự kiện",
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="vi" className={`${firaSans.variable} ${firaCode.variable}`}>
      <body className="flex h-dvh flex-col antialiased">
        <a
          href="#main"
          className="sr-only focus:not-sr-only focus:absolute focus:left-3 focus:top-3 focus:z-50 focus:rounded-md focus:bg-primary focus:px-3 focus:py-2 focus:text-on-primary"
        >
          Bỏ qua đến nội dung
        </a>
        <Header />
        <main id="main" tabIndex={-1} data-scroll="main" className="min-h-0 flex-1 overflow-y-auto">
          {children}
        </main>
      </body>
    </html>
  );
}
