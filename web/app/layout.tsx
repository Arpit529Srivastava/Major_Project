import "./globals.css";
import type { Metadata } from "next";
import Nav from "@/components/Nav";
import Backdrop from "@/components/Backdrop";

export const metadata: Metadata = {
  title: "Early-Stage Diabetic Retinopathy Detection",
  description: "Research prototype: tiled multiple-instance learning with attention heatmaps. Not a medical device.",
};

const THEME_INIT = `(function(){var d=document.documentElement,t;try{t=localStorage.getItem("theme")}catch(e){}if(t!=="light"&&t!=="dark"){t=window.matchMedia&&matchMedia("(prefers-color-scheme: light)").matches?"light":"dark"}d.dataset.theme=t})()`;

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" suppressHydrationWarning>
      <head><script dangerouslySetInnerHTML={{ __html: THEME_INIT }} /></head>
      <body>
        <Backdrop />
        <Nav />
        <main>{children}</main>
        <footer className="foot"><div className="wrap">
          <span>Dayananda Sagar College of Engineering, Dept. of ISE, 2026-27. Team: Arpit Srivastava, Aditi, Astha Mishra, Hritik Kumar P. Guide: Prof. Vijetha.</span>
          <span><b>Research prototype, not a medical device and not for clinical use.</b> Do not use it to diagnose, screen or decide treatment.</span>
        </div></footer>
      </body>
    </html>
  );
}
