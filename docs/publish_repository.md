# Publishing the repository

Run these from the project folder. They need the [GitHub CLI](https://cli.github.com) and `gh auth login`.

```bash
# 1. Create it as private and push the full history
gh repo create rskd-cv2-tracker --private --source . --remote origin --push

# 2. When you are ready to submit, make it public
gh repo edit --visibility public --accept-visibility-change-consequences

# 3. The commit ID for the form. The two lines must be the same.
git rev-parse HEAD
git ls-remote origin -h refs/heads/main
```

Without the GitHub CLI: create an empty private repository named `rskd-cv2-tracker` on github.com (no README, no licence), then

```bash
git remote add origin https://github.com/YOUR_USERNAME/rskd-cv2-tracker.git
git push -u origin main
```

and later change it under Settings, General, Danger Zone, Change visibility. Open the link in a private browser window to check that it works.
