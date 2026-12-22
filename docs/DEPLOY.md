# Deploying the online demo (Streamlit Community Cloud)

1. Sign in at [share.streamlit.io](https://share.streamlit.io) with the GitHub account that owns this repository.
2. **Create app**, then deploy from GitHub: repository `harishameed33/cimflow`, branch `main`, main file
   `streamlit_app.py`.
3. Choose the app URL (for example `cimflow`) and, under advanced settings, Python 3.12 or 3.13. No secrets are needed.
4. **Deploy.** The first start takes a few minutes. Every push to `main` then updates the app.

The limits are at the top of `studio_app/studio/demo.py`. One simulation runs at a time and the others wait. Visitors'
folders are temporary: they are deleted after three hours without use, and also whenever the server restarts.
The app goes to sleep after some hours without visitors, and any visitor can wake it.

To try the demo locally (Linux or macOS): `streamlit run streamlit_app.py`.

The ready-made results in `studio_app/examples_data` are made with `python tools/make_examples.py`.
