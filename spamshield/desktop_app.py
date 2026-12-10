"""Windows Tk dashboard backed by the local SQLite database."""
from __future__ import annotations

import tkinter as tk
from tkinter import messagebox, ttk

from .credentials import store_credential
from .database import Database
from .email_monitor import AuthenticationError, ImapMonitor, validate_account, verify_connection
from .inference import LocalDetector


class Dashboard:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("SpamShield AI — Local Protection")
        self.root.geometry("1050x700")
        self.db = Database()
        self.detector = LocalDetector("email")
        self.monitors = []
        with self.db.connect() as conn:
            rows = conn.execute("SELECT connection_status FROM email_accounts ORDER BY id DESC").fetchall()
        self.saved_email_status = next((row[0] for row in rows if row[0] == "Authentication Failed"), None)
        self.style = ttk.Style()
        try:
            self.style.theme_use("clam")
        except tk.TclError:
            pass
        self.style.configure("TFrame", background="#0b1220")
        self.style.configure("TLabel", background="#0b1220", foreground="#e5edf8", font=("Segoe UI", 10))
        self.style.configure("Title.TLabel", font=("Segoe UI", 20, "bold"), foreground="#ffffff")
        self.style.configure("Card.TLabel", font=("Segoe UI", 18, "bold"), foreground="#56d4be")
        self.style.configure("TButton", padding=8)
        self.root.configure(bg="#0b1220")
        self._build()
        self.refresh()
        self.root.protocol("WM_DELETE_WINDOW", self.close)

    def _build(self):
        frame = ttk.Frame(self.root, padding=22)
        frame.pack(fill="both", expand=True)
        top = ttk.Frame(frame)
        top.pack(fill="x")
        ttk.Label(top, text="SpamShield AI", style="Title.TLabel").pack(side="left")
        ttk.Label(top, text="LOCAL • OFFLINE CLASSIFICATION", foreground="#8fa2bd").pack(side="right", pady=8)
        ttk.Label(frame, text="Protection is monitor-only. Email scanning requires a trained local model and a configured IMAP account.", foreground="#ffd27a").pack(anchor="w", pady=(8, 16))
        cards = ttk.Frame(frame)
        cards.pack(fill="x", pady=(0, 18))
        self.card_vars = {}
        for key, title in (("total", "Scanned"), ("spam", "Spam"), ("phishing", "Phishing"), ("quarantined", "Quarantined"), ("legitimate", "Legitimate")):
            card = ttk.Frame(cards, padding=14, relief="solid")
            card.pack(side="left", fill="x", expand=True, padx=4)
            ttk.Label(card, text=title, foreground="#8fa2bd").pack(anchor="w")
            var = tk.StringVar(value="0")
            self.card_vars[key] = var
            ttk.Label(card, textvariable=var, style="Card.TLabel").pack(anchor="w", pady=(6, 0))
        toolbar = ttk.Frame(frame)
        toolbar.pack(fill="x", pady=(0, 10))
        ttk.Button(toolbar, text="Configure IMAP account", command=self.configure_account).pack(side="left")
        ttk.Button(toolbar, text="Start monitor", command=self.start_monitors).pack(side="left", padx=8)
        ttk.Button(toolbar, text="Refresh", command=self.refresh).pack(side="left")
        ttk.Button(toolbar, text="Quarantine / restore", command=self.review_quarantine).pack(side="left", padx=8)
        ttk.Button(toolbar, text="Sender lists", command=self.sender_lists).pack(side="left")
        self.auto_var = tk.BooleanVar(value=self.db.setting("auto_quarantine", "false") == "true")
        ttk.Checkbutton(frame, text="Enable automatic email quarantine using the validation-calibrated threshold", variable=self.auto_var,
                        command=self.set_auto_quarantine).pack(anchor="w", pady=(0, 8))
        initial = f"Email model: {'available' if self.detector.available else 'not trained'} • Offline"
        if self.saved_email_status:
            initial = "Authentication Failed • Reconfigure and test the account to resume monitoring"
        self.status = tk.StringVar(value=initial)
        ttk.Label(toolbar, textvariable=self.status, foreground="#9aaec9").pack(side="right")
        ttk.Label(frame, text="Recent local activity", style="Title.TLabel", font=("Segoe UI", 14, "bold")).pack(anchor="w", pady=(8, 8))
        columns = ("created_at", "source", "sender", "subject", "label", "risk")
        self.table = ttk.Treeview(frame, columns=columns, show="headings", height=18)
        widths = {"created_at": 170, "source": 80, "sender": 220, "subject": 300, "label": 110, "risk": 90}
        for col in columns:
            self.table.heading(col, text=col.replace("_", " ").title())
            self.table.column(col, width=widths[col], anchor="w")
        self.table.pack(fill="both", expand=True)

    def refresh(self):
        stats = self.db.stats()
        for key, var in self.card_vars.items():
            var.set(str(stats[key]))
        for row in self.table.get_children():
            self.table.delete(row)
        for item in stats["recent"]:
            risk = f"{item['risk']:.3f}" if item["risk"] is not None else "—"
            self.table.insert("", "end", values=(item["created_at"][:19], item["source"], item["sender"] or "", item["subject"] or item["snippet"] or "", item["label"] or "unavailable", risk))
        self.root.after(5000, self._scheduled_refresh)

    def _scheduled_refresh(self):
        if self.root.winfo_exists():
            self.refresh()

    def configure_account(self):
        win = tk.Toplevel(self.root)
        win.title("Secure email account setup")
        win.transient(self.root)
        win.resizable(False, False)
        fields = {}
        for row, (key, label, initial) in enumerate((("address", "Email address", ""), ("host", "IMAP server", "imap.gmail.com"), ("port", "TLS port", "993"), ("folder", "Folder", "INBOX"), ("password", "App password", ""))):
            ttk.Label(win, text=label).grid(row=row, column=0, sticky="w", padx=12, pady=7)
            entry = ttk.Entry(win, width=42, show="•" if key == "password" else "")
            entry.insert(0, initial)
            entry.grid(row=row, column=1, sticky="ew", padx=12, pady=7)
            fields[key] = entry
        note = ("Gmail: imap.gmail.com, port 993, SSL/TLS. Enable IMAP and use a Google App Password (16 characters); "
                "this app does not support OAuth. The password is tested first and stored in Windows Credential Manager only after success.")
        ttk.Label(win, text=note, wraplength=430).grid(row=5, column=0, columnspan=2, padx=12, pady=8)
        test_state = {"ok": False, "config": None, "password": None}

        def values():
            return validate_account(fields["address"].get(), fields["host"].get(), fields["port"].get(),
                                    fields["folder"].get(), fields["password"].get())

        def invalidate(_event=None):
            test_state.update(ok=False, config=None, password=None)

        for entry in fields.values():
            entry.bind("<KeyRelease>", invalidate)

        def test():
            try:
                config = values()
                self.status.set("Disconnected • Testing secure IMAP connection…")
                win.configure(cursor="watch")
                win.update_idletasks()
                result = verify_connection(*config)
                test_state.update(ok=True, config=config[:4], password=config[4])
                self.status.set("Connected • Email account test succeeded")
                messagebox.showinfo("Connection successful", result, parent=win)
            except AuthenticationError as exc:
                self.status.set("Authentication Failed • Login rejected")
                messagebox.showerror("Authentication failed", str(exc), parent=win)
            except Exception as exc:
                self.status.set("Disconnected • Connection test failed")
                messagebox.showerror("Connection test failed", str(exc), parent=win)
            finally:
                win.configure(cursor="")

        def save():
            if not test_state["ok"]:
                messagebox.showwarning("Test required", "Test the connection successfully before saving or enabling monitoring.", parent=win)
                return
            try:
                current = values()
            except ValueError as exc:
                messagebox.showerror("Account settings changed", str(exc), parent=win)
                return
            if current[:4] != test_state["config"] or current[4] != test_state["password"]:
                invalidate()
                messagebox.showwarning("Test required", "Account fields changed after the successful test. Test this exact configuration before saving.", parent=win)
                return
            address, host, port, folder = test_state["config"]
            secret = test_state["password"]
            try:
                reference = store_credential(address, secret)
                with self.db.connect() as db:
                    db.execute("""INSERT INTO email_accounts(address,host,port,folder,credential_blob,enabled)
                                  VALUES(?,?,?,?,?,1) ON CONFLICT(address) DO UPDATE SET host=excluded.host,port=excluded.port,
                                  folder=excluded.folder,credential_blob=excluded.credential_blob,enabled=1""",
                               (address, host, port, folder, reference.encode("utf-8")))
                fields["password"].delete(0, "end")
                test_state["password"] = None
                win.destroy()
                self.status.set("Connected • Account saved; monitoring is not started")
                messagebox.showinfo("Account saved", "Connection verified and credential stored in Windows Credential Manager. Click Start monitor when ready.")
            except Exception:
                self.status.set("Disconnected • Could not save account")
                messagebox.showerror("Could not save account", "Windows could not store the credential securely. Check Credential Manager access and try again.", parent=win)

        ttk.Button(win, text="Test Connection", command=test).grid(row=6, column=0, sticky="w", padx=12, pady=10)
        ttk.Button(win, text="Save account", command=save).grid(row=6, column=1, sticky="e", padx=12, pady=10)

    def start_monitors(self):
        if not self.detector.available:
            messagebox.showwarning("Local model required", "No trained email model is available. Run `python -m spamshield.cli prepare` then `python -m spamshield.cli train`.")
            return
        with self.db.connect() as db:
            ids = [r[0] for r in db.execute("SELECT id FROM email_accounts WHERE enabled=1")]
        if not ids:
            messagebox.showinfo("No accounts", "Configure an IMAP account first.")
            return
        active = {monitor.account_id for monitor in self.monitors if monitor.thread and monitor.thread.is_alive()}
        for account_id in ids:
            if account_id in active:
                continue
            monitor = ImapMonitor(account_id, self.db, self.detector, self._set_status)
            monitor.start()
            self.monitors.append(monitor)
        self.status.set("Monitoring Active • IMAP over TLS • periodic polling • local inference")

    def set_auto_quarantine(self):
        enabled = self.auto_var.get()
        if enabled:
            if not self.detector.available or not self.detector.metadata.get("quarantine_threshold_calibrated"):
                self.auto_var.set(False)
                messagebox.showwarning("Quarantine unavailable", "This model has no validation-calibrated threshold, so automatic quarantine cannot be enabled.")
                return
            confirm = messagebox.askyesno("Enable email quarantine?", "High-confidence messages will be moved to the SpamShield_Quarantine folder on your IMAP server. You can restore them here. Continue?")
            if not confirm:
                self.auto_var.set(False)
                return
        self.db.set_setting("auto_quarantine", "true" if enabled else "false")
        self.status.set("Automatic quarantine enabled" if enabled else "Monitor-only mode")

    def review_quarantine(self):
        win = tk.Toplevel(self.root)
        win.title("Quarantined email — review and restore")
        win.geometry("900x430")
        tree = ttk.Treeview(win, columns=("id", "date", "sender", "subject", "label", "risk"), show="headings")
        for col, width in (("id", 60), ("date", 160), ("sender", 220), ("subject", 300), ("label", 100), ("risk", 80)):
            tree.heading(col, text=col.title()); tree.column(col, width=width, anchor="w")
        tree.pack(fill="both", expand=True, padx=10, pady=10)
        rows = self.db.quarantine_records()
        for row in rows:
            risk = f"{row['risk']:.3f}" if row["risk"] is not None else "—"
            tree.insert("", "end", iid=str(row["message_id"]), values=(row["message_id"], row["created_at"][:19], row["sender"] or "", row["subject"] or "", row["label"] or "", risk))
        ttk.Label(win, text="Messages are moved, never permanently deleted. Restore requires the IMAP server's MOVE extension and Message-ID support.").pack(anchor="w", padx=10)

        def restore_selected():
            selected = tree.selection()
            if not selected:
                messagebox.showinfo("Select a message", "Select a quarantined message first.", parent=win)
                return
            message_id = int(selected[0])
            record = next((x for x in rows if x["message_id"] == message_id), None)
            if not record:
                return
            try:
                ImapMonitor(record["email_account_id"], self.db, self.detector).restore(message_id)
                tree.delete(selected[0])
                self.refresh()
                messagebox.showinfo("Restored", "The message was moved back to its original folder.", parent=win)
            except Exception as exc:
                messagebox.showerror("Restore failed", str(exc), parent=win)
        ttk.Button(win, text="Restore selected", command=restore_selected).pack(anchor="e", padx=10, pady=10)

    def sender_lists(self):
        win = tk.Toplevel(self.root)
        win.title("Trusted and blocked senders")
        win.geometry("640x400")
        tree = ttk.Treeview(win, columns=("kind", "sender"), show="headings", height=12)
        tree.heading("kind", text="List"); tree.heading("sender", text="Email address")
        tree.column("kind", width=110); tree.column("sender", width=440)
        tree.pack(fill="both", expand=True, padx=10, pady=10)
        entry = ttk.Entry(win, width=42); entry.pack(side="left", padx=10, pady=10, fill="x", expand=True)

        def refresh():
            tree.delete(*tree.get_children())
            with self.db.connect() as conn:
                for kind, table in (("Trusted", "trusted_senders"), ("Blocked", "blocked_senders")):
                    for row in conn.execute(f"SELECT sender FROM {table} ORDER BY sender"):
                        tree.insert("", "end", values=(kind, row[0]))

        def add(kind: str):
            from email.utils import parseaddr
            address = parseaddr(entry.get())[1].strip().lower()
            if not address or "@" not in address:
                messagebox.showerror("Invalid sender", "Enter a valid email address.", parent=win)
                return
            table = "trusted_senders" if kind == "trusted" else "blocked_senders"
            other = "blocked_senders" if kind == "trusted" else "trusted_senders"
            with self.db.connect() as conn:
                conn.execute(f"DELETE FROM {other} WHERE sender=?", (address,))
                conn.execute(f"INSERT OR IGNORE INTO {table}(sender,created_at) VALUES(?,CURRENT_TIMESTAMP)", (address,))
            entry.delete(0, "end"); refresh()

        buttons = ttk.Frame(win); buttons.pack(fill="x", padx=10)
        ttk.Button(buttons, text="Add trusted", command=lambda: add("trusted")).pack(side="left")
        ttk.Button(buttons, text="Add blocked", command=lambda: add("blocked")).pack(side="left", padx=8)

        def remove():
            selected = tree.selection()
            if not selected:
                return
            kind, sender = tree.item(selected[0], "values")
            table = "trusted_senders" if kind == "Trusted" else "blocked_senders"
            with self.db.connect() as conn:
                conn.execute(f"DELETE FROM {table} WHERE sender=?", (sender,))
            refresh()
        ttk.Button(buttons, text="Remove selected", command=remove).pack(side="right")
        refresh()

    def _set_status(self, message):
        try:
            self.root.after(0, lambda: self.status.set(message))
        except tk.TclError:
            pass

    def close(self):
        for monitor in self.monitors:
            monitor.stop()
        self.root.destroy()


def run():
    root = tk.Tk()
    Dashboard(root)
    root.mainloop()
