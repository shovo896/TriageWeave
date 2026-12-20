# Deploy to Oracle Cloud Always Free VM

The Oracle account and VM must exist before this script can deploy. Do not send
the SSH private key or account password in chat.

1. Create an Oracle Cloud Free Tier account. Oracle asks for payment card
   verification during signup, even when using Always Free resources.
2. In OCI Console, create a Compute instance using **Ubuntu 24.04** and the
   **VM.Standard.A1.Flex (Ampere ARM)** Always Free shape. Choose up to the
   current Always Free allocation, typically 2 OCPUs and 12 GB RAM. Assign a
   public IPv4 address. Download the SSH private key when prompted and keep it
   outside the repository. Allow inbound TCP port 22 from your own IP. Do not
   open application port 8000 publicly.
3. On your Windows PC, open PowerShell in this repository and run:

   ```powershell
   .\deploy_oracle.ps1 -VmIp 'YOUR_VM_PUBLIC_IP' -PrivateKeyPath 'C:\path\to\ssh-private-key.key'
   ```

   The script uploads the committed repository to the private VM over SSH,
   installs Docker, builds an ARM-compatible CPU image, creates a persistent
   Docker volume, and starts one container. Re-running it updates the app while
   preserving the volume. It generates a random admin password and an optional
   inbound ticket API key on the VM. It does not put GitHub credentials on the VM.

4. On the VM, get your login password with:

   ```bash
   cat ~/.config/smart-ticket-triage/admin-password
   ```

   View startup logs with `sudo docker logs -f smart-ticket-triage`. The first
   run downloads Qwen; wait for `Application startup complete`.

5. On your Windows PC, keep a second PowerShell terminal open with:

   ```powershell
   ssh -i 'C:\path\to\ssh-private-key.key' -L 8000:127.0.0.1:8000 ubuntu@YOUR_VM_PUBLIC_IP
   ```

   Open `http://127.0.0.1:8000/` on your own PC and sign in. The HTTP hop runs
   through the encrypted SSH tunnel. Other people cannot open this local URL.

The Docker volume stores SQLite, the Qwen download, and continual-learning
checkpoints. This setup intentionally exposes only SSH to the internet. To
share a stable public URL later, configure a domain and HTTPS reverse proxy;
set `AUTH_COOKIE_SECURE=true` at that point. Do not publish bare HTTP with the
admin password.
