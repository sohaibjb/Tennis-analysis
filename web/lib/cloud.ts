export const MAX_BYTES = 250 * 1024 * 1024;

export function configured() {
  const env = process.env;
  return Boolean(
    env.MODAL_API_URL && /^https:\/\/[a-z0-9-]+(?:\.[a-z0-9-]+)?\.modal\.run\/?$/i.test(env.MODAL_API_URL)
    && env.MODAL_PROXY_KEY && env.MODAL_PROXY_SECRET && (env.ANALYSIS_KEY?.length ?? 0) >= 20
    && (env.BLOB_READ_WRITE_TOKEN || (env.BLOB_STORE_ID && env.VERCEL_OIDC_TOKEN))
  );
}
