import Dashboard from "./dashboard";
import { configured } from "../lib/cloud";
import demo from "../public/demo/rally.json";

export const dynamic = "force-dynamic";

export default function Home() {
  return <Dashboard demo={demo} connected={configured()} />;
}
