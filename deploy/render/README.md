# Deploy the planner service on Render

This guide puts the text-to-level planner service on Render's free plan. The service runs as an image-backed web service, from the public image `docker.io/ankitgole07/realmweaver-planner`. The dashboard labels follow Render's documentation from December 2026, and the dashboard may word some of them slightly differently.

## Before you start

You need these four things:

1. A Render account. Sign-in with GitHub works. No payment card is needed for the free plan.
2. The public image on Docker Hub: `docker.io/ankitgole07/realmweaver-planner:2026-12-26.2`. It is already pushed.
3. An OpenRouter key only for this service, with its own low credit limit, for example $1. Set the limit on OpenRouter's Keys page, where you edit the key. A Render restart clears the service's in-process daily budget, so this limit is the hard cap on spending.
4. An access token for the service. Generate one in PowerShell:

```powershell
python -c "import secrets; print(secrets.token_urlsafe(24))"
```

Keep the token in a password manager. Never put it in git or in chat.

## Step 1: Put the secrets in an environment group (optional)

An environment group keeps the secrets in one place. If you skip it, add the variables to the service directly in step 4.

1. In the Render Dashboard, open **Environment Groups** and click **New Environment Group**.
2. Name it `realmweaver-planner-secrets`.
3. Add these variables:

| Key | Value |
|---|---|
| `OPENROUTER_API_KEY` | the dedicated OpenRouter key |
| `PLANNER_ACCESS_TOKEN` | the token you generated |
| `PLANNER_DAILY_BUDGET_USD` | `0.20` (optional; the default is `0.50`) |

4. Save the group.

Do not add `PORT`. Render sets it to `10000`, and the image reads it.

## Step 2: Create the web service from the image

1. Click **New**, then **Web Service**.
2. Under **Source Code**, choose **Existing Image**.
3. In **Image URL**, enter `docker.io/ankitgole07/realmweaver-planner:2026-12-26.2`. The image is public, so no registry credential is needed.
4. Continue to the service settings.

## Step 3: Set the service settings

| Setting | Value |
|---|---|
| Name | `realmweaver-planner`. If the name is taken, Render adds a suffix to the URL |
| Region | the region nearest to your users, for example Virginia (US East). It cannot change later |
| Instance Type | **Free** (0.1 CPU, 512 MB) |

## Step 4: Add the environment variables

Do one of these:
- Link the environment group from step 1 to the service.
- Add `OPENROUTER_API_KEY` and `PLANNER_ACCESS_TOKEN`, plus `PLANNER_DAILY_BUDGET_USD` if you want it, as service variables.

## Step 5: Set the advanced settings

| Setting | Value |
|---|---|
| Health Check Path | `/healthz` |
| Docker Command | leave empty; the image's command starts uvicorn on `$PORT` |

## Step 6: Deploy

1. Click **Deploy Web Service**.
2. Open the service's **Logs**. A good start shows these two lines:
   - `Uvicorn running on http://0.0.0.0:10000`
   - `planner.service INFO solver warm after ... s`. At 0.1 CPU, this line comes about 35 to 55 s after start.
3. Wait until the status says **Live**.
4. Copy the service URL from the top of the service page. It looks like `https://realmweaver-planner.onrender.com`, or that name with a suffix.

## Step 7: Check the service

Open `https://<service-url>/healthz` in a browser. The reply should show:
- `"model_key_set": true`
- `"access_token_required": true`
- `"solver_warm": true`, about a minute after start

Test one request with your token in PowerShell. The token stays in this window only.

```powershell
$env:PLANNER_ACCESS_TOKEN = Read-Host -Prompt "Access token"
Invoke-RestMethod -Method Post -Uri "https://<service-url>/levels" -Headers @{ "X-Access-Token" = $env:PLANNER_ACCESS_TOKEN } -ContentType "application/json" -Body '{"prompt": "mostly forest with a few lakes, 3 by 2"}'
```

The reply holds the spec, the checks, `satisfied`, and an `image` path. Open `https://<service-url>/levels/<id>.png` to see the level.

## Deploy a new image later

1. Build and push a new tag. See "Deploy the text-to-level service" in the main README.
2. In the service's **Settings**, change the image tag, and save.
3. Click **Manual Deploy**. An image-backed service does not redeploy by itself when a new image is pushed.

## If something fails

| Symptom | Cause and fix |
|---|---|
| `Not Found` from `*.onrender.com` on every path | No service at that hostname. Copy the exact URL from the service page |
| The first request takes up to about a minute | The free service spun down after 15 minutes idle and is starting again. Measured: `/healthz` after 17.5 s, solver warm after 42.6 s |
| `503` with "no model key configured" | `OPENROUTER_API_KEY` is not set on the service, or the group is not linked |
| `401` | The `X-Access-Token` header does not match `PLANNER_ACCESS_TOKEN` |
| `502` with "planning failed" | OpenRouter refused the call, for example because the key has no credit left. The service logs give the reason |
| `503` with "daily model budget reached" | The day's budget is used. It resets at 00:00 UTC, or on a restart |
| `429` | More than 20 requests in one minute |

## Limits of the free plan

- After 15 minutes without traffic, the service spins down, and the next request waits about a minute.
- A restart clears stored levels and the rate-limit and budget counters.
- Render may restart a free service at any time, and says free instances are not for production.
- 750 free instance hours per workspace per month cover one service running all month.
