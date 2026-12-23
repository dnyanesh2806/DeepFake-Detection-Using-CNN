@echo off
powershell -NoProfile -WindowStyle Hidden -Command "if ((Test-NetConnection -ComputerName 127.0.0.1 -Port 7860 -WarningAction SilentlyContinue).TcpTestSucceeded) { Start-Process 'http://localhost:7860/' } else { Start-Process -FilePath 'C:\Python314\pythonw.exe' -ArgumentList 'app.py' -WorkingDirectory '%~dp0' -WindowStyle Hidden }"
