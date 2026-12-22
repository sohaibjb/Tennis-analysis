# Connect RallyScope to Modal

Run PowerShell from the repository folder containing `config.yaml`. The demo uses the included replay. Uploading a new match requires an authenticated Modal workspace and a private Vercel Blob store.

## 1. Sign in

This checkout has an isolated Modal CLI. On a fresh checkout, create it first with `python -m venv .modal-env` and `.\.modal-env\Scripts\python.exe -m pip install modal==1.7.1`.

```powershell
.\.modal-env\Scripts\modal.exe setup
.\.modal-env\Scripts\modal.exe token info
```

Complete the sign-in in your browser and select the workspace that will pay for processing. [Modal getting started](https://modal.com/docs/guide/getting-started)

## 2. Deploy the worker

The worker uses CPU processing by default. Start with a short clip because CPU analysis can take longer. Cloud jobs use compute credits and may incur charges. The bundled demo works without starting a cloud job. [Modal pricing](https://modal.com/pricing)

```powershell
.\.modal-env\Scripts\python.exe deploy_modal.py --check
.\.modal-env\Scripts\python.exe deploy_modal.py
```

The first command checks the local model files. The second uploads them to the private `tennis-analysis-models` volume and deploys the `tennis-analysis` app. Keep the HTTPS endpoint ending in `.modal.run` printed for the `api` function.

If Windows reports `[Errno 11001] getaddrinfo failed`, DNS lookup failed during a network request. The uploader retries each model up to three times. If the connection remains unavailable, rerun the deployment command once connectivity returns. It compares the contents of existing files and skips matching models. Use `--replace` only when you intend to overwrite the deployed weights.

If all three models finished uploading and only the worker build failed, rerun the deployment without transferring the weights again.

```powershell
.\.modal-env\Scripts\python.exe deploy_modal.py --code-only
```

This checkout includes the trained ball and court models and the public player detector, totaling about 288 MB. On a fresh Git checkout, supply the model files listed by `--check`. The app runs at most one analysis at a time, scales down to zero and has a 30-minute job timeout.

### Optional GPU upgrade

To use an NVIDIA L4 later, add a payment method in **Settings → Usage & Billing → Manage payment details**. Run the command below to reuse the existing models. Omit `--gpu` to return to CPU processing. [Modal GPU requirements](https://modal.com/docs/guide/gpu)

```powershell
.\.modal-env\Scripts\python.exe deploy_modal.py --code-only --gpu
```

## 3. Authorize Vercel

```powershell
.\.modal-env\Scripts\modal.exe workspace proxy-tokens create --name rallyscope-vercel
```

Copy the proxy token ID and secret directly into Vercel's project environment variables. Modal shows the secret once. Save it in your password manager. Your CLI sign-in token stays on your computer. [Modal proxy tokens](https://modal.com/docs/guide/webhook-proxy-auth)

| Vercel variable | Value |
| --- | --- |
| `MODAL_API_URL` | The API function URL from the deployment |
| `MODAL_PROXY_KEY` | Proxy token ID beginning with `wk-` |
| `MODAL_PROXY_SECRET` | Matching proxy secret beginning with `ws-` |
| `ANALYSIS_KEY` | A random passphrase of at least 20 characters that you enter in the upload form |
| `BLOB_READ_WRITE_TOKEN` | Credential for a private Vercel Blob store, or use the linked store's managed `BLOB_STORE_ID` and `VERCEL_OIDC_TOKEN` |

For example, generate an analysis key locally with `python -c "import secrets; print(secrets.token_urlsafe(32))"`. Keep all values server-side. The worker receives short-lived URLs scoped to the input and output files for each job.

## 4. Deploy the page and try a clip

1. Import the repository into Vercel, set **Root Directory** to `web`, select **Next.js**, and use Node.js 22 or newer. Include the web files and generated demo media in the deployed revision.
2. Under Storage, create a **private** Blob store and connect it to the project. Set the environment variables above for the environment you plan to test, then deploy or redeploy.
3. Open **Upload video**, select a landscape MP4 up to 5 minutes, 250 MB, 1080p and 60 fps, enter the analysis key and select **Analyze video**. The included local `input_videos/vid1.mp4` works as a short first test.
4. Keep the tab open while the job runs. You can follow the analysis in the Modal dashboard under **Apps → tennis-analysis → process**. When the dashboard loads, test playback and select **Export** to save your results. Video links last one hour. Private input and output objects have a one-day expiration.

For local testing, put the same variables in `web/.env.local`, run `npm.cmd ci` and `npm.cmd run dev` from `web`, and open the printed URL. The demo also works with an empty environment.

If the upload dialog shows demo mode, check the variables and redeploy. If Modal returns an authorization error, verify that both proxy values belong to the worker's workspace and environment. [Private Vercel Blob storage](https://vercel.com/docs/vercel-blob/private-storage)
