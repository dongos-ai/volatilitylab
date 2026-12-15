import { createRoot } from "react-dom/client";
import "@fontsource/fira-sans/latin-400.css";
import "@fontsource/fira-sans/latin-500.css";
import "@fontsource/fira-sans/latin-600.css";
import "@fontsource/fira-code/latin-400.css";
import "@fontsource/fira-code/latin-500.css";
import "virtual:aqrt-tokens.css";
import "../../styles/global.css";
import IndustryStudy from "./index";

// An unopened file has no hash. Avoid rewriting it to the dashboard's default route.
if (!location.hash.startsWith("#/industry")) history.replaceState(null, "", "#/industry");
const root = document.getElementById("root");
if (!root) throw new Error("Study root missing");
createRoot(root).render(<IndustryStudy standalone />);
