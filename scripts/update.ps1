# Topic Watch updater for Windows
# Usage: irm https://raw.githubusercontent.com/0xzerolight/topic_watch/main/scripts/update.ps1 | iex
#   or:  powershell -ExecutionPolicy Bypass -File update.ps1
#
# The Windows counterpart of scripts/update.sh; keep the two in step. Failures use
# "throw", never "exit": under irm|iex an exit closes the user's PowerShell window,
# and the error message with it.

$ErrorActionPreference = 'Stop'

$ImageRepo = "ghcr.io/0xzerolight/topic_watch"
$InstallDir = if ($env:TOPIC_WATCH_DIR) { $env:TOPIC_WATCH_DIR } else { Join-Path $env:LOCALAPPDATA "TopicWatch" }
# This script changes directory, which would move a relative path.
$InstallDir = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($InstallDir)
$EnvFile = Join-Path $InstallDir ".env"
$ComposeFile = Join-Path $InstallDir "docker-compose.yml"
$DataDir = Join-Path $InstallDir "data"

function Write-Info($msg)  { Write-Host "[+] $msg" -ForegroundColor Green }
function Write-Warn($msg)  { Write-Host "[!] $msg" -ForegroundColor Yellow }
function Write-Err($msg)   { Write-Host "[x] $msg" -ForegroundColor Red }

# Read a key's value out of .env, or $null if absent. Quotes and an inline
# comment are Compose syntax, not part of the value.
function Get-EnvVar($key, $file) {
    if (-not (Test-Path $file)) { return $null }
    $line = Get-Content $file | Where-Object { $_ -match "^$([regex]::Escape($key))=" } | Select-Object -First 1
    if (-not $line) { return $null }
    $value = ($line -split '=', 2)[1]
    if ($value -match '^\s*(["''])(.*?)\1') { return $Matches[2] }
    return ($value -replace '(^|\s+)#.*$', '').Trim()
}

function Set-EnvVar($key, $value, $file) {
    $line = "$key=$value"
    if (Test-Path $file) {
        $kept = @(Get-Content $file | Where-Object { $_ -notmatch "^$([regex]::Escape($key))=" })
        Set-Content -Path $file -Value ($kept + $line) -Encoding ASCII
    } else {
        Set-Content -Path $file -Value $line -Encoding ASCII
    }
}

# Run a docker query and return its output, or $null if it failed. 'Continue'
# because Windows PowerShell turns redirected stderr into a terminating error under
# 'Stop'.
function Get-DockerOutput([string[]]$Arguments) {
    $ErrorActionPreference = 'Continue'
    $output = & docker @Arguments 2>$null
    if ($LASTEXITCODE -eq 0) { return ($output | Select-Object -First 1) }
    return $null
}

function Get-AppVersion {
    $code = "from app import __version__; print(__version__)"
    $version = Get-DockerOutput @("compose", "exec", "-T", "topic-watch", "python", "-c", $code)
    if ($version) { return $version }
    return "unknown"
}

# The digest reference of the image the current container was created from, or
# $null if there is no container or its image was built locally.
function Get-RunningImage {
    $container = Get-DockerOutput @("compose", "ps", "-aq", "topic-watch")
    if (-not $container) { return $null }
    $image = Get-DockerOutput @("inspect", "--format", "{{.Image}}", $container)
    if (-not $image) { return $null }
    return Get-DockerOutput @("image", "inspect", "--format", "{{index .RepoDigests 0}}", $image)
}

function Start-App {
    & docker compose up -d | Out-Host
    return ($LASTEXITCODE -eq 0)
}

# Up to two minutes: the first start of a new version backs up and migrates the
# database before it answers.
function Wait-Healthy {
    Write-Info "Waiting for health check..."
    for ($i = 0; $i -lt 120; $i++) {
        try {
            $response = Invoke-WebRequest -Uri "http://${ProbeHost}:$Port/health" -UseBasicParsing -TimeoutSec 5
            if ($response.StatusCode -eq 200) { return $true }
        } catch {}
        Start-Sleep -Seconds 1
    }
    return $false
}

function Get-Backups {
    $backupDir = Join-Path $DataDir "backups"
    if (-not (Test-Path $backupDir)) { return @() }
    return @(Get-ChildItem -Path $backupDir -Filter "topic_watch.*.db" -File | Sort-Object Name)
}

# Put back the database as it was before this update. The app writes a backup before
# it migrates, so a backup newer than $lastBackup is this update's, and the oldest of
# those predates every migration it ran. An older one is never used: no new backup
# means nothing was migrated, and the database is current as it stands. The replaced
# database is set aside, not deleted. Runs with the container stopped.
function Restore-Backup($lastBackup) {
    $backup = Get-Backups | Where-Object { $_.Name -gt $lastBackup } | Select-Object -First 1
    if (-not $backup) { return }
    $db = Join-Path $DataDir "topic_watch.db"
    if (-not (Test-Path $db)) { throw "no database at $db" }
    # Copy first: if this fails, nothing has been moved yet. Onto a fresh path, because
    # the copy would write through a symlink left there.
    Remove-Item "$db.restore" -Force -ErrorAction SilentlyContinue
    Copy-Item $backup.FullName "$db.restore" -Force
    foreach ($suffix in "", "-wal", "-shm") {
        Remove-Item "$db.failed-update$suffix" -Force -ErrorAction SilentlyContinue
        if (Test-Path "$db$suffix") { Move-Item "$db$suffix" "$db.failed-update$suffix" }
    }
    Move-Item "$db.restore" $db
    Write-Info "Restored the database from $($backup.FullName)"
    Write-Info "The database the failed update left is kept as $db.failed-update; delete it when you no longer need it."
}

# --- Validate install ---
if (-not (Test-Path $ComposeFile)) {
    Write-Err "Topic Watch not found at $InstallDir"
    Write-Host "  Install first: irm https://raw.githubusercontent.com/0xzerolight/topic_watch/main/scripts/install.ps1 | iex"
    throw "Topic Watch not found at $InstallDir"
}

$Port = if ($env:TOPIC_WATCH_PORT) { $env:TOPIC_WATCH_PORT } else { Get-EnvVar "TOPIC_WATCH_PORT" $EnvFile }
if (-not $Port) { $Port = "8000" }
$BindAddr = if ($env:TOPIC_WATCH_BIND_ADDR) { $env:TOPIC_WATCH_BIND_ADDR } else { Get-EnvVar "TOPIC_WATCH_BIND_ADDR" $EnvFile }
# Where /health answers from this machine: a port published on one LAN address does
# not answer on localhost.
$ProbeHost = if ($BindAddr -in @($null, "", "0.0.0.0", "127.0.0.1")) { "localhost" } else { $BindAddr }

Push-Location $InstallDir
try {
    $currentVersion = Get-AppVersion
    Write-Info "Current version: $currentVersion"

    # What to return to if the update fails: the image in use, and the newest backup
    # that existed before it. The container is asked first: a compose file that
    # hardcodes its image ignores .env, so the digest there may never have run.
    $previousImage = Get-RunningImage
    if (-not $previousImage) { $previousImage = Get-EnvVar "TOPIC_WATCH_IMAGE" $EnvFile }
    $lastBackup = Get-Backups | Select-Object -Last 1 | ForEach-Object { $_.Name }
    if (-not $lastBackup) { $lastBackup = "" }

    # --- Pull new image ---
    # The tag is named explicitly (the process environment overrides .env for
    # Compose): .env pins a digest, and a plain pull would fetch that one again.
    Write-Info "Pulling latest image..."
    $env:TOPIC_WATCH_IMAGE = "${ImageRepo}:latest"
    & docker compose pull
    if ($LASTEXITCODE -ne 0) { throw "docker compose pull failed; nothing was changed." }

    # Compose files from before 1.5.0 name the image directly, which makes the digest
    # in .env (and a rollback to it) a no-op. Only that line is rewritten: the rest of
    # the file may carry the user's own edits. .NET, because Set-Content in Windows
    # PowerShell would re-encode the file.
    $compose = [IO.File]::ReadAllText($ComposeFile)
    $hardcoded = "(?m)^([ \t]*image:[ \t]*)[`"']?$([regex]::Escape($ImageRepo))(:latest)?[`"']?[ \t]*(?=\r?$)"
    if ($compose -match $hardcoded) {
        $rewritten = [regex]::Replace($compose, $hardcoded, "`$1`$`${TOPIC_WATCH_IMAGE:-${ImageRepo}:latest}")
        [IO.File]::WriteAllText($ComposeFile, $rewritten)
        Write-Info "docker-compose.yml now takes its image from .env"
    }

    # Any other image named there, such as a release tag, is the user's own choice: it
    # stays, and it decides what runs, whatever this script pulled and pinned.
    $ownImage = Get-Content $ComposeFile |
        Where-Object { $_ -match "^\s*image:.*$([regex]::Escape($ImageRepo))" -and $_ -notmatch "TOPIC_WATCH_IMAGE" } |
        Select-Object -First 1
    if ($ownImage) {
        Write-Warn "docker-compose.yml names its image directly:"
        Write-Warn "  $($ownImage.Trim())"
        Write-Warn "That line decides which version runs, not this updater. To get updates, edit"
        Write-Warn "$ComposeFile and change the line to:"
        Write-Warn "  image: `${TOPIC_WATCH_IMAGE:-${ImageRepo}:latest}"
    }

    # Pin the digest just pulled, so the next restart reruns this specific image
    # instead of a movable "latest" tag.
    $newDigest = Get-DockerOutput @("inspect", "--format", "{{index .RepoDigests 0}}", "${ImageRepo}:latest")
    if ($newDigest) {
        Set-EnvVar "TOPIC_WATCH_IMAGE" $newDigest $EnvFile
        Remove-Item Env:TOPIC_WATCH_IMAGE
    } else {
        Write-Warn "Could not resolve a pinned digest for ${ImageRepo}:latest; running unpinned this cycle."
    }
    Write-Info "Restarting Topic Watch..."
    $healthy = (Start-App) -and (Wait-Healthy)
    Remove-Item Env:TOPIC_WATCH_IMAGE -ErrorAction SilentlyContinue

    if ($healthy) {
        if ($ownImage) {
            Write-Warn "Restarted version $(Get-AppVersion), the one docker-compose.yml names."
        } else {
            Write-Info "Updated: $currentVersion -> $(Get-AppVersion)"
        }
        Write-Info "Database backups: $(Join-Path $DataDir 'backups')"
    } else {
        # A failed update must not leave the install pointed at the new image.
        Write-Err "Health check failed after update!"
        # Shown now: the rollback replaces this container, and its logs go with it.
        & docker compose logs --tail 50 | Out-Host
        $logsHint = "  Check logs:    cd `"$InstallDir`"; docker compose logs"
        if (-not $previousImage) {
            Write-Warn "No previously recorded image digest to roll back to."
            Write-Host $logsHint
            throw "The update failed."
        }

        Write-Warn "Rolling back to the previously running image: $previousImage"
        Set-EnvVar "TOPIC_WATCH_IMAGE" $previousImage $EnvFile
        # The previous version refuses to start on a database a newer one has
        # migrated. Never touch the database unless the container is known to be
        # stopped.
        $restored = $false
        & docker compose stop
        if ($LASTEXITCODE -eq 0) {
            try {
                Restore-Backup $lastBackup
                $restored = $true
            } catch {
                Write-Warn "Could not restore the database: $_"
            }
        }
        $null = Start-App

        if (Wait-Healthy) {
            Write-Warn "The update failed and was undone. The previous version is running again."
            throw "The update failed and was undone."
        }
        Write-Err "The previous version did not pass its health check either."
        Write-Host $logsHint
        if (-not $restored) {
            Write-Host "  The database could not be restored automatically. By hand:"
            Write-Host "                 docker compose down"
            Write-Host "                 Remove-Item data\topic_watch.db-wal, data\topic_watch.db-shm"
            Write-Host "                 Copy-Item data\backups\<backup>.db data\topic_watch.db"
            Write-Host "                 docker compose up -d"
        }
        throw "The update failed, and so did the rollback."
    }
} finally {
    Remove-Item Env:TOPIC_WATCH_IMAGE -ErrorAction SilentlyContinue
    Pop-Location
}
