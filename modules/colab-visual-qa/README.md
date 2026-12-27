# colab-visual-qa

Put screenshots in a folder, get a JSON report of clipped text, overlaps, low contrast, raw translation keys and more,
and optionally differences between platforms.

## Setup

1. In your Google Cloud project, enable the Colab API (`colaboratory.googleapis.com`) and create an OAuth client of type
   **Desktop app**. Keep its JSON outside this repository, for example as `~/.config/ultra-kit/client.json`.
2. On your own computer:
   ```sh
   python3 consent.py --scope colab --client-secret ~/.config/ultra-kit/client.json --out ~/.config/ultra-kit/colab-token.json
   python3 consent.py --scope drive --client-secret ~/.config/ultra-kit/client.json --out ~/.config/ultra-kit/drive-token.json   # optional cache
   ```
3. `export COLAB_TOKEN_PATH=... GOOGLE_CLOUD_QUOTA_PROJECT=your-project` and optionally `DRIVE_TOKEN_PATH`.
4. `pip install -r ../../requirements.txt`

## Run

```sh
python3 colab_runner.py run captures/ --out report/
python3 colab_runner.py sweep     # after a crash or a "stop_unconfirmed" result
```

- Three GPU types (G4, 80 GB A100, H100) are requested at once; the first that passes the VRAM check is used and the others
  are deleted. **This can briefly bill more than one runtime.**
- A cold start installs vLLM and downloads a large model (tens of GB from Hugging Face), which takes many minutes of billed
  time. Queued runs on the same machine take over the warm runtime.
- With `DRIVE_TOKEN_PATH` the installed packages and compile cache are kept in your Drive (`drive.file` scope: the kit sees
  only its own files; old generations are permanently deleted). It uses several GB of storage. The cache is saved after the
  results are back on your computer, inside what is left of `--timeout`; a slow or failed save only sets `cache_note`.
- More than 200 images (counted as files whose image header can be read), or (without `LOCAL_VLM_BASE_URL`) a missing
  setting or unusable token file, returns at once with no contrast results. Later failures keep the contrast measurements
  already made.
- Ctrl-C, SIGTERM and `--timeout` end the run and still write `report.json`; once is enough. If the model's results are
  already back, the run succeeds and only the unfinished cache save and contrast measurements are skipped.
- `LOCAL_VLM_BASE_URL` (any OpenAI-compatible vision server, `LOCAL_VLM_MODEL`) is used when no Colab GPU is available.
- `operation error 9` for a GPU type (`colab_outcomes` in `report.json`, also quoted by a `colab_unavailable` error) means
  Colab has no free GPU of that type right now. Try again later, or set `LOCAL_VLM_BASE_URL`.
- `report.json`: `status` (`complete`, `partial`, `failed`), `images`, `flagged`, `parity`, `contrast_check`,
  `rejected_inputs`, `runtime_cleanup` (`confirmed_404`, `handed_off`, `not_started`, `stop_unconfirmed`).
- `cache`: `off` (no `DRIVE_TOKEN_PATH`), `stored` (saved on this run), `hit`
  (restored), `warm` (reused a running runtime), `fallback_cold` (Drive trouble; installed from scratch or not saved, and
  `cache_note` gives a one-line reason).
- Exit codes: `run` and `sweep` exit `0` on success, `1` on failure, `2` on wrong arguments. A failure to get an access token is
  `error.code: "auth"` (the message says whether to sign in again or retry later). It can also happen during a run: `runtime_cleanup` tells whether
  a GPU may still be running (`stop_unconfirmed`: run `sweep`).
- Only regular files named `.png`, `.jpg`, `.jpeg` or `.webp` that hold a PNG, JPEG or WebP image of at most 178,956,970
  pixels are inspected (about 178 megapixels; split a longer capture). A file with one of these names that cannot be used,
  a symlink, and a file whose path looks like a secret are listed in `rejected_inputs` with the reason. Files with other
  extensions (`.heic`, `.gif`, `.bmp`, ...) are skipped and not listed.
  Large images are decoded a few at a time so that intake holds at most that many pixels at once.
- What the model answers is checked on your computer: an image whose answer is out of shape or over the length limits has
  `status: "error"` and none of that text is copied.
- Symlinks and files whose path looks like a secret (`*token*`, `*.key`, ...) are not uploaded. Screenshots can contain
  personal data; check what you capture.

The contrast measurement (`wcag-pixel-1`) finds text on flat backgrounds and can miss text over photographs.
The Public Colab API and Colab GPU availability change; check the official documentation.

Architecture, contracts, and guards: [docs/architecture.md](../../docs/architecture.md).
