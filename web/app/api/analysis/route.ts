import { createHmac, randomUUID, timingSafeEqual } from "node:crypto";
import { head, issueSignedToken, presignUrl } from "@vercel/blob";
import { configured, MAX_BYTES } from "../../../lib/cloud";

export const maxDuration = 60;
const minute = 60_000;

function reply(data: unknown, status = 200) {
  return Response.json(data, { status, headers: { "Cache-Control": "private, no-store" } });
}

function same(value: unknown, expected: string) {
  if (typeof value !== "string") return false;
  const a = Buffer.from(value);
  const b = Buffer.from(expected);
  return a.length === b.length && timingSafeEqual(a, b);
}

function sign(job: string) {
  return createHmac("sha256", process.env.ANALYSIS_KEY!).update(job).digest("base64url");
}

async function readUrl(pathname: string, minutes: number) {
  const token = await issueSignedToken({ pathname, operations: ["get"], validUntil: Date.now() + minutes * minute });
  return (await presignUrl(token, { operation: "get", pathname, access: "private" })).presignedUrl;
}

async function writeUrl(pathname: string, mime: string, limit: number, minutes: number) {
  const rules = { allowedContentTypes: [mime], maximumSizeInBytes: limit };
  const token = await issueSignedToken({ pathname, operations: ["put"], validUntil: Date.now() + minutes * minute, ...rules });
  const url = await presignUrl(token, {
    operation: "put", pathname, access: "private", addRandomSuffix: false, allowOverwrite: false,
    ttlDays: 1, ...rules,
  });
  return url.presignedUrl;
}

async function modal(path: string, body?: object) {
  const response = await fetch(process.env.MODAL_API_URL!.replace(/\/$/, "") + path, {
    method: body ? "POST" : "GET",
    headers: {
      "Modal-Key": process.env.MODAL_PROXY_KEY!,
      "Modal-Secret": process.env.MODAL_PROXY_SECRET!,
      "Content-Type": "application/json",
    },
    body: body ? JSON.stringify(body) : undefined,
    cache: "no-store", redirect: "error", signal: AbortSignal.timeout(40_000),
  });
  if (!response.ok) throw new Error("Modal HTTP " + response.status);
  return response.json();
}

export async function POST(request: Request) {
  if (!configured()) return reply({ error: "Cloud analysis is not connected. You can still explore the demo." }, 503);
  if (!request.headers.get("content-type")?.startsWith("application/json") ||
      Number(request.headers.get("content-length")) > 4096) return reply({ error: "Invalid request." }, 400);
  const body = await request.json().catch(() => null);
  if (!body || typeof body !== "object") return reply({ error: "Invalid request." }, 400);
  try {
    if (body.action === "upload") {
      if (!same(body.key, process.env.ANALYSIS_KEY!)) return reply({ error: "Incorrect analysis key." }, 403);
      const id = randomUUID();
      const job = id + "." + (Date.now() + 120 * minute);
      const upload = await writeUrl("matches/" + id + "/source.mp4", "video/mp4", MAX_BYTES, 30);
      return reply({ upload, ticket: job + "." + sign(job) });
    }
    // Only an owner of the short-lived, per-job ticket can launch or read this job.
    const [id, expires, mac] = typeof body.ticket === "string" ? body.ticket.split(".") : [];
    if (!id || !same(mac, sign(id + "." + expires)) || Number(expires) <= Date.now())
      return reply({ error: "This session expired. Start a new analysis." }, 403);
    const prefix = "matches/" + id + "/";
    const source = prefix + "source.mp4";
    const video = prefix + "annotated.mp4";
    const data = prefix + "analysis.json";
    if (body.action === "start") {
      const file = await head(source);
      if (!file.size || file.size > MAX_BYTES || file.contentType !== "video/mp4" ||
          !new URL(file.url).hostname.endsWith(".private.blob.vercel-storage.com"))
        return reply({ error: "Expected an MP4 in private storage." }, 400);
      const [input, output, stats] = await Promise.all([
        readUrl(source, 75), writeUrl(video, "video/mp4", 1024 ** 3, 75),
        writeUrl(data, "application/json", 4 * 1024 ** 2, 75),
      ]);
      return reply(await modal("/jobs", { id, source: input, video: output, data: stats }));
    }
    if (body.action === "status") {
      const result = await modal("/jobs/" + id);
      if (result.status !== "ready") return reply(result);
      const [url, stats] = await Promise.all([readUrl(video, 60), readUrl(data, 5)]);
      const response = await fetch(stats, { cache: "no-store", signal: AbortSignal.timeout(10_000) });
      if (!response.ok) throw new Error("Results unavailable");
      return reply({ status: "ready", video: url, analysis: await response.json() });
    }
    return reply({ error: "Unknown action." }, 400);
  } catch (error) {
    // An SDK error may contain a signed link. Keep logs free of delegated credentials.
    console.error("Analysis request failed", error instanceof Error ? error.name : "Unknown error");
    return reply({ error: "The analysis service could not be reached. Check the Modal and Blob connection." }, 502);
  }
}
