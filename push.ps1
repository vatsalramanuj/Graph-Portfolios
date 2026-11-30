
$ErrorActionPreference = "Stop"

# Generate commit message from current date and time
$Message = Get-Date -Format "yyyy-MM-dd"

# Stage all changes
git add .
if ($LASTEXITCODE -ne 0) { exit 1 }

# Commit only if there are staged changes
git diff --cached --quiet

if ($LASTEXITCODE -eq 1) {
    git commit -m "$Message"
    if ($LASTEXITCODE -ne 0) { exit 1 }
}
elseif ($LASTEXITCODE -ne 0) {
    exit 1
}
else {
    Write-Host "No changes to commit."
}

# Push to GitHub
git push origin main
if ($LASTEXITCODE -ne 0) { exit 1 }

Write-Host "Successfully pushed updates!"
