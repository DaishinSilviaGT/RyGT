// SPDX-License-Identifier: GPL-2.0-only
using System;
using System.IO;
using System.Threading.Tasks;
using System.Windows.Forms;
using Kind = RyGT.LoaderForm.SaveImport173.SaveKind;

namespace RyGT
{
    partial class LoaderForm
    {
        void SaveMenu(Button owner)
        {
            var menu = new ContextMenuStrip();
            menu.Items.Add("Check save and media", null, async delegate { await ManageSave("scan"); });
            menu.Items.Add("Convert or migrate to 1.73", null, async delegate { await ManageSave("convert"); });
            menu.Items.Add("Import from another RyGT folder", null, delegate { ImportGt7Save(); });
            menu.Items.Add("Back up now", null, async delegate { await ManageSave("backup"); });
            menu.Items.Add("Roll back save...", null, async delegate { await ManageSave("restore"); });
            menu.Items.Add("Choose live save location...", null, async delegate { await ManageSave("move"); });
            menu.Items.Add("Use default save location", null, async delegate { await ManageSave("reset"); });
            menu.Closed += delegate { if (!PostIfAlive(this, menu.Dispose)) menu.Dispose(); };
            menu.Show(owner, 0, owner.Height);
        }

        string PickSaveDirectory(string title, string start, bool create)
        {
            using (var d = new FolderBrowserDialog { Description = title, ShowNewFolderButton = create })
            {
                if (Directory.Exists(start)) d.SelectedPath = start;
                return d.ShowDialog(this) == DialogResult.OK ? d.SelectedPath : null;
            }
        }
        string Template173()
        {
            using (var d = new OpenFileDialog {
                Title = "Choose your own fresh 1.73 save with 42 records",
                Filter = "GT7 save|gt7save.bin;gt7s173.bin", CheckFileExists = true })
                return d.ShowDialog(this) == DialogResult.OK ? d.FileName : null;
        }
        bool ConfirmSave(string text)
        {
            return MessageBox.Show(this, text, "GT7 saves", MessageBoxButtons.YesNo,
                MessageBoxIcon.Question, MessageBoxDefaultButton.Button2) == DialogResult.Yes;
        }
        async Task ManageSave(string action)
        {
            if (busy || IsGameRunning()) return;
            string install = root;
            busy = true;
            try
            {
                RefreshState();
                string slot = SaveImport173.Slot(install);
                var kind = action == "backup" || action == "restore"
                    ? SaveImport173.ArchiveKind(slot) : SaveImport173.Inspect(slot);
                string summary = SaveImport173.Describe(kind) + "\n" + slot + "\n\n";
                if (action == "scan")
                {
                    string media = await Task.Run(() => SaveImport173.Media(slot, install));
                    MessageBox.Show(this, summary + media + "\n\nBackups\n" + SaveImport173.Archive(slot), "GT7 saves");
                    return;
                }
                if (action == "convert")
                {
                    await Task.Run(() => PrepareSave173(install, true));
                    return;
                }
                string result;
                if (action == "restore")
                {
                    string folder = PickSaveDirectory("Choose a dated backup. Current progress will also be archived.",
                        SaveImport173.Archive(slot), false);
                    if (folder == null) return;
                    string detail = await Task.Run(() => {
                        string source = SaveImport173.Snapshot(folder);
                        return SaveImport173.Describe(SaveImport173.Inspect(source)) + "\n" + SaveImport173.Media(source, install);
                    });
                    if (!ConfirmSave(summary + "Restore the following snapshot?\n" + folder + "\n" + detail +
                        "\n\nYour current folder is archived first. Select the matching game version and run Set up after restoring.")) return;
                    string kept = await Task.Run(() => SaveImport173.Change(install, kind, null, folder, expectedSlot: slot));
                    result = "Snapshot restored. Run Set up for the matching game version.\nPrevious folder\n" + kept;
                }
                else if (action == "backup")
                    result = "Verified backup\n" + await Task.Run(() => SaveImport173.Backup(install));
                else
                {
                    string parent = action == "reset" ? null : PickSaveDirectory(
                        "Pick a local NTFS folder outside RyGT. RyGT will create a new CUSA24769 directory inside it.", "", true);
                    if (parent == null && action != "reset") return;
                    if (!ConfirmSave(summary + "Copy this save and use " + (parent == null ? "default storage" :
                        Path.Combine(parent, GameLayout.TitleId) + " through a Windows junction") +
                        "?\nThe original files and earlier backups stay in their current storage. Keep the drive connected.")) return;
                    string kept = await Task.Run(() => SaveImport173.Relocate(install, parent, slot));
                    result = "Active save\n" + SaveImport173.Slot(install) + "\nOriginal retained at\n" + kept;
                }
                MessageBox.Show(this, result, "GT7 saves");
            }
            catch (OperationCanceledException) { }
            catch (Exception e) { MessageBox.Show(this, e.Message, "Save operation stopped", MessageBoxButtons.OK, MessageBoxIcon.Warning); }
            finally { busy = false; RefreshState(); }
        }

        // Called on the preparation worker. WinForms dialogs run only on the owner thread.
        void PrepareSave173(string install, bool manual)
        {
            string slot = SaveImport173.Slot(install);
            Kind kind = SaveImport173.Inspect(slot);
            if (kind == Kind.Empty || kind == Kind.Current173)
            {
                if (manual) Invoke(new Action(() => MessageBox.Show(this, SaveImport173.Describe(kind) +
                    ". No conversion needed.", "GT7 saves")));
                return;
            }
            if (!IsHandleCreated)
                throw new InvalidDataException("Open the latest RyGT Launcher and use Settings > Game > GT7 saves to migrate this save.");
            string media = SaveImport173.Media(slot, install), template = null;
            bool proceed = false, standard = false;
            Invoke(new Action(delegate
            {
                string details = SaveImport173.Describe(kind) + "\n" + slot + "\n\n" + media +
                    "\n\nThe full original will be kept in\n" + SaveImport173.Archive(slot) + "\n\n";
                if (kind == Kind.Legacy173)
                {
                    MessageBox.Show(this, details + "This older gt7s173.bin needs the latest launcher. " +
                        "RyGT will now migrate it to gt7save.bin, including its milestones.", "GT7 1.73 save migration");
                    proceed = true;
                    return;
                }
                if (kind == Kind.Mixed || kind == Kind.Both173)
                {
                    var choice = MessageBox.Show(this, details + "Which progress should be active?\n" +
                        "Yes = use gt7s173.bin (older launcher)\nNo = use gt7save.bin" +
                        (kind == Kind.Mixed ? " (convert 1.71)" : " (current 1.73)") +
                        "\nCancel = keep both unchanged. The two garages cannot be combined.",
                        "Choose GT7 save", MessageBoxButtons.YesNoCancel, MessageBoxIcon.Question, MessageBoxDefaultButton.Button3);
                    if (choice == DialogResult.Cancel) return;
                    standard = choice == DialogResult.No;
                    if (!standard || kind == Kind.Both173) { proceed = true; return; }
                }
                if (!ConfirmSave(details + "Convert the 1.71 save to 1.73?\nChoose your own fresh 1.73 file for the four new records. " +
                    "This is experimental. Choose No to stop without changing the save.")) return;
                template = Template173();
                proceed = template != null;
            }));
            if (!proceed) throw new OperationCanceledException("Save migration cancelled. Your files were left unchanged.");
            SetStatus("Verifying and archiving the complete GT7 save...");
            string backup = SaveImport173.Change(install, kind, template, null, standard, slot);
            Invoke(new Action(() => MessageBox.Show(this, "GT7 1.73 save ready. Verify your garage, progress and media offline.\n" +
                "Use GT7 saves > Roll back save to restore the original.\n\n" + backup, "GT7 saves")));
        }
    }
}
