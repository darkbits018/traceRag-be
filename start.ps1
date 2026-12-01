$client = New-Object System.Net.Sockets.TcpClient
try {
  $client.Connect('127.0.0.1', 8010)
  $client.Close()
  Write-Host 'TraceRAG backend already running on http://localhost:8010'
  exit 0
} catch {
  $client.Close()
}

Set-Location $PSScriptRoot
Write-Host 'Starting TraceRAG backend on http://localhost:8010'
$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path $python)) {
  throw "TraceRAG virtual environment is missing: $python"
}
& $python -m uvicorn app.main:app --port 8010
exit $LASTEXITCODE
