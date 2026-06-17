import React from "react";
import ReactDOM from "react-dom/client";

import { App } from "./App";


const container = document.getElementById("root");

if (!container) {
	throw new Error("Missing #root element for Local Thin Client webview.");
}

ReactDOM.createRoot(container).render(
	<React.StrictMode>
		<App />
	</React.StrictMode>,
);
