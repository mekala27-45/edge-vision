// GitHub's Linux runner ships Chrome. Local builds work without it.
if (process.env.GITHUB_ACTIONS === "true" && process.platform === "linux")
  await import("./browser.mjs");
