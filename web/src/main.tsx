import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import App from "./App";
import Bench from "./Bench";

const isBench = location.pathname.startsWith("/bench");
createRoot(document.getElementById("root")!).render(<StrictMode>{isBench ? <Bench /> : <App />}</StrictMode>);
