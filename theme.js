(() => {
	const root = document.documentElement;
	const mq = window.matchMedia("(prefers-color-scheme: dark)");

	const readStored = () => {
		try {
			const v = localStorage.getItem("theme");
			return v === "light" || v === "dark" ? v : null;
		} catch {
			return null;
		}
	};

	const writeStored = (v) => {
		try {
			if (v) localStorage.setItem("theme", v);
			else localStorage.removeItem("theme");
		} catch {}
	};

	const currentTheme = () => {
		if (root.dataset.theme === "light" || root.dataset.theme === "dark") {
			return root.dataset.theme;
		}
		return mq.matches ? "dark" : "light";
	};

	const stored = readStored();
	if (stored) {
		root.dataset.theme = stored;
	}

	const syncButton = (btn) => {
		const isDark = currentTheme() === "dark";
		const label = isDark ? "Switch to light mode" : "Switch to dark mode";
		btn.setAttribute("aria-label", label);
		btn.title = label;
	};

	document.addEventListener("DOMContentLoaded", () => {
		const btn = document.getElementById("theme-toggle");
		if (!btn) return;
		syncButton(btn);
		btn.addEventListener("click", () => {
			const next = currentTheme() === "dark" ? "light" : "dark";
			const sys = mq.matches ? "dark" : "light";
			if (next === sys) {
				delete root.dataset.theme;
				writeStored(null);
			} else {
				root.dataset.theme = next;
				writeStored(next);
			}
			syncButton(btn);
		});
		mq.addEventListener("change", () => syncButton(btn));
		window.addEventListener("storage", (e) => {
			if (e.key !== "theme") return;
			if (e.newValue === "light" || e.newValue === "dark") {
				root.dataset.theme = e.newValue;
			} else {
				delete root.dataset.theme;
			}
			syncButton(btn);
		});
	});
})();
