import { ExternalLink } from "lucide-react";

export function LocalSetupLink() {
  return (
    <a className="setup-link" href="https://github.com/sohaibjb/Tennis-analysis#1-install"
      target="_blank" rel="noopener noreferrer">
      Local setup on GitHub <ExternalLink size={14} aria-hidden="true" />
    </a>
  );
}

export function LocalSetup() {
  return (
    <div className="local-setup">
      <strong>Run RallyScope on your computer</strong>
      <p>Try a higher detection resolution for small balls. A compatible GPU can speed up processing.</p>
      <p>The demo’s trained model files are separate from the code. The guide covers the files you need and how to start with public models.</p>
      <LocalSetupLink />
    </div>
  );
}
