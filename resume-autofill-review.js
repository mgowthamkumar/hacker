/**
 * AutoHire Context-Aware Resume Extraction Review, Verification & Confirmation Component
 * Features:
 * - Document-type gating (blocks automatic prefill for cover letters, job applications, non-resumes)
 * - Evidence, source section, confidence level, and validation status display per field
 * - Ambiguity resolution (radio choice among competing candidates) & medium-confidence verification
 * - Inline editing and manual entry fallback when extraction fails or fields are missing
 * - Non-destructive merge: NEVER overwrites existing non-empty profile values with null/empty
 * - Native accessible <dialog> confirmation before applying or saving extracted values
 */
(function (root, factory) {
    if (typeof define === "function" && define.amd) {
        define([], factory);
    } else if (typeof module === "object" && module.exports) {
        module.exports = factory();
    } else {
        root.AutoHireResumeReview = factory();
    }
})(typeof self !== "undefined" ? self : this, function () {
    "use strict";

    function escapeHtml(str) {
        return String(str == null ? "" : str)
            .replace(/&/g, "&amp;")
            .replace(/</g, "&lt;")
            .replace(/>/g, "&gt;")
            .replace(/"/g, "&quot;")
            .replace(/'/g, "&#39;");
    }

    function statusMeta(field) {
        if (!field || field.status === "blocked_non_resume") {
            return { icon: "⛔", label: "Blocked (Non-Resume)", cls: "badge-blocked" };
        }
        if (field.status === "ambiguous") {
            return { icon: "⚠️", label: "Ambiguous • Choose Option", cls: "badge-uncertain" };
        }
        if (field.confidence_level === "high" && field.value) {
            return { icon: "✅", label: "Verified • High Confidence", cls: "badge-verified" };
        }
        if (field.confidence_level === "medium" && field.value) {
            return { icon: "🔎", label: "Needs Verification • Medium", cls: "badge-uncertain" };
        }
        if (field.status === "rejected") {
            return { icon: "🚫", label: "Rejected (Unverified)", cls: "badge-blocked" };
        }
        return { icon: "⭕", label: "Missing • Kept Empty", cls: "badge-missing" };
    }

    /**
     * Pure non-destructive merge helper (also exported for Node/frontend unit tests).
     * Never overwrites existing non-empty profile values with null, undefined, or "".
     * Only automatically applies high-confidence fields unless `includeVerifiedDrafts` has explicit user choices.
     */
    function computeSafeProfileMerge(existingProfile, parsedResult, userSelections = {}) {
        const current = { ...(existingProfile || {}) };
        const result = {
            applied: {},
            preservedExisting: [],
            skippedEmpty: [],
            blocked: false
        };

        if (!parsedResult || !parsedResult.allow_autofill) {
            result.blocked = true;
            return result;
        }

        const cand = parsedResult.candidate || {};
        const fieldMap = [
            { targetKey: "fullName", src: cand.full_name, label: "Full Name" },
            { targetKey: "emailAddress", src: cand.email, label: "Email Address" },
            { targetKey: "mobileNumber", src: cand.phone, label: "Mobile Number" },
            { targetKey: "dob", src: cand.dob, label: "Date of Birth" },
            { targetKey: "location", src: cand.location, label: "Location" },
            { targetKey: "githubProfile", src: cand.github, label: "GitHub Profile" },
            { targetKey: "linkedinProfile", src: cand.linkedin, label: "LinkedIn Profile" },
            { targetKey: "leetcodeProfile", src: cand.leetcode, label: "LeetCode Profile (Optional)" }
        ];

        for (const item of fieldMap) {
            const existingVal = current[item.targetKey];
            const hasExisting = typeof existingVal === "string" ? existingVal.trim() !== "" : Boolean(existingVal);
            const userDraft = userSelections[item.targetKey];
            const srcField = item.src || {};

            let chosenVal = "";
            let isUserConfirmed = false;

            if (typeof userDraft === "string" && userDraft.trim() !== "") {
                chosenVal = userDraft.trim();
                isUserConfirmed = true;
            } else if (srcField.auto_prefill === true && srcField.confidence_level === "high" && srcField.value) {
                chosenVal = String(srcField.value).trim();
            }

            if (!chosenVal) {
                if (hasExisting) {
                    result.preservedExisting.push({ key: item.targetKey, label: item.label, value: existingVal, reason: "Existing value preserved (extracted value missing or uncertain)" });
                } else {
                    result.skippedEmpty.push({ key: item.targetKey, label: item.label, status: srcField.status || "missing" });
                }
                continue;
            }

            // Never overwrite existing non-empty profile value unless user explicitly confirmed replacement
            if (hasExisting && existingVal !== chosenVal && !isUserConfirmed) {
                result.preservedExisting.push({
                    key: item.targetKey,
                    label: item.label,
                    value: existingVal,
                    extractedCandidate: chosenVal,
                    reason: "Existing value retained pending explicit user confirmation"
                });
                continue;
            }

            result.applied[item.targetKey] = chosenVal;
        }

        // Skills & career preferences
        const data = parsedResult.data || {};
        if (typeof userSelections.skills === "string" && userSelections.skills.trim() !== "") {
            result.applied.skills = userSelections.skills.trim();
        } else if (data.skills && String(data.skills).trim() !== "") {
            const existingSkills = String(current.skills || "").trim();
            if (!existingSkills) {
                result.applied.skills = String(data.skills).trim();
            } else {
                // Merge unique skills non-destructively
                const mergedSet = new Set(existingSkills.split(",").map(s => s.trim()).filter(Boolean));
                String(data.skills).split(",").map(s => s.trim()).filter(Boolean).forEach(s => mergedSet.add(s));
                result.applied.skills = Array.from(mergedSet).join(", ");
            }
        }

        ["userType", "experienceLevel", "preferredDomain"].forEach((k) => {
            const draft = userSelections[k];
            if (draft && String(draft).trim() !== "") {
                result.applied[k] = String(draft).trim();
            } else if (data[k] && String(data[k]).trim() !== "" && !current[k]) {
                result.applied[k] = String(data[k]).trim();
            }
        });

        if (Array.isArray(parsedResult.education) && parsedResult.education.length > 0) {
            result.applied.education = parsedResult.education;
        }
        if (Array.isArray(parsedResult.experience) && parsedResult.experience.length > 0) {
            result.applied.experience = parsedResult.experience;
        }
        if (Array.isArray(parsedResult.certifications) && parsedResult.certifications.length > 0) {
            result.applied.certifications = parsedResult.certifications;
            const certNames = parsedResult.certifications.map(c => (typeof c === "string" ? c : (c && c.name) || "")).filter(Boolean);
            if (typeof userSelections.certificationDetails === "string" && userSelections.certificationDetails.trim() !== "") {
                result.applied.certificationDetails = userSelections.certificationDetails.trim();
            } else if (certNames.length > 0 && !current.certificationDetails) {
                result.applied.certificationDetails = certNames.join(", ");
            }
        } else if (typeof userSelections.certificationDetails === "string" && userSelections.certificationDetails.trim() !== "") {
            result.applied.certificationDetails = userSelections.certificationDetails.trim();
        }
        if (Array.isArray(parsedResult.projects) && parsedResult.projects.length > 0) {
            result.applied.extractedProjects = parsedResult.projects;
        }

        return result;
    }

    function injectStylesOnce() {
        if (typeof document === "undefined" || document.getElementById("autohire-review-styles")) return;
        const style = document.createElement("style");
        style.id = "autohire-review-styles";
        style.textContent = `
            .ah-review-panel {
                margin-top: 18px;
                background: rgba(15, 23, 42, 0.9);
                border: 1px solid rgba(56, 189, 248, 0.28);
                border-radius: 16px;
                padding: 20px;
                color: #f8fafc;
                text-align: left;
            }
            .ah-review-header {
                display: flex;
                justify-content: space-between;
                align-items: flex-start;
                flex-wrap: wrap;
                gap: 12px;
                margin-bottom: 14px;
                padding-bottom: 12px;
                border-bottom: 1px solid rgba(255, 255, 255, 0.1);
            }
            .ah-doc-type-pill {
                display: inline-flex;
                align-items: center;
                gap: 6px;
                padding: 5px 12px;
                border-radius: 999px;
                font-size: 0.8rem;
                font-weight: 700;
                text-transform: uppercase;
                letter-spacing: 0.05em;
            }
            .ah-doc-valid {
                background: rgba(34, 197, 94, 0.16);
                color: #4ade80;
                border: 1px solid rgba(34, 197, 94, 0.4);
            }
            .ah-doc-blocked {
                background: rgba(239, 68, 68, 0.16);
                color: #fca5a5;
                border: 1px solid rgba(239, 68, 68, 0.45);
            }
            .ah-alert-banner {
                padding: 14px 16px;
                border-radius: 12px;
                background: rgba(239, 68, 68, 0.14);
                border: 1px solid rgba(239, 68, 68, 0.42);
                color: #fecaca;
                font-size: 0.94rem;
                line-height: 1.5;
                margin-bottom: 14px;
            }
            .ah-fields-grid {
                display: grid;
                grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
                gap: 12px;
                margin-top: 12px;
            }
            .ah-field-card {
                background: rgba(30, 41, 59, 0.7);
                border: 1px solid rgba(255, 255, 255, 0.12);
                border-radius: 12px;
                padding: 12px 14px;
                display: flex;
                flex-direction: column;
                gap: 8px;
            }
            .ah-field-card.is-uncertain {
                border-color: rgba(234, 179, 8, 0.6);
                background: rgba(234, 179, 8, 0.08);
            }
            .ah-field-card.is-verified {
                border-color: rgba(34, 197, 94, 0.45);
            }
            .ah-field-card.is-missing {
                border-style: dashed;
                border-color: rgba(148, 163, 184, 0.35);
            }
            .ah-field-top {
                display: flex;
                justify-content: space-between;
                align-items: center;
                gap: 8px;
                flex-wrap: wrap;
            }
            .ah-field-label {
                font-size: 0.85rem;
                font-weight: 700;
                color: #e2e8f0;
            }
            .ah-status-badge {
                font-size: 0.74rem;
                font-weight: 700;
                padding: 3px 9px;
                border-radius: 999px;
                display: inline-flex;
                align-items: center;
                gap: 4px;
            }
            .badge-verified { background: rgba(34, 197, 94, 0.16); color: #4ade80; border: 1px solid rgba(34, 197, 94, 0.4); }
            .badge-uncertain { background: rgba(234, 179, 8, 0.18); color: #fde047; border: 1px solid rgba(234, 179, 8, 0.45); }
            .badge-missing { background: rgba(148, 163, 184, 0.15); color: #cbd5e1; border: 1px solid rgba(148, 163, 184, 0.3); }
            .badge-blocked { background: rgba(239, 68, 68, 0.16); color: #fca5a5; border: 1px solid rgba(239, 68, 68, 0.4); }
            .ah-field-input {
                width: 100%;
                min-height: 44px;
                padding: 9px 12px;
                border-radius: 10px;
                border: 1px solid rgba(255, 255, 255, 0.18);
                background: rgba(15, 23, 42, 0.85);
                color: #f8fafc;
                font-size: 0.94rem;
            }
            .ah-field-input:focus-visible {
                outline: 2px solid #38bdf8;
                outline-offset: 2px;
            }
            .ah-evidence-box {
                font-size: 0.78rem;
                color: #94a3b8;
                line-height: 1.45;
                background: rgba(15, 23, 42, 0.55);
                border-radius: 8px;
                padding: 7px 9px;
            }
            .ah-radio-group {
                display: flex;
                flex-direction: column;
                gap: 6px;
                border: none;
                padding: 0;
                margin: 0;
            }
            .ah-radio-option {
                display: flex;
                align-items: flex-start;
                gap: 8px;
                font-size: 0.84rem;
                color: #f1f5f9;
                background: rgba(15, 23, 42, 0.7);
                padding: 8px 10px;
                border-radius: 8px;
                cursor: pointer;
                border: 1px solid rgba(234, 179, 8, 0.28);
            }
            .ah-radio-option input {
                width: 18px;
                height: 18px;
                margin-top: 2px;
                accent-color: #38bdf8;
                flex-shrink: 0;
            }
            .ah-section-grid {
                display: grid;
                grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
                gap: 12px;
                margin-top: 14px;
            }
            .ah-subpanel {
                background: rgba(30, 41, 59, 0.55);
                border: 1px solid rgba(255, 255, 255, 0.1);
                border-radius: 12px;
                padding: 12px 14px;
            }
            .ah-subpanel h4 {
                font-size: 0.88rem;
                color: #38bdf8;
                margin-bottom: 8px;
            }
            .ah-item-list {
                list-style: none;
                display: flex;
                flex-direction: column;
                gap: 8px;
                font-size: 0.82rem;
                color: #cbd5e1;
                padding: 0;
                margin: 0;
            }
            .ah-actions-bar {
                display: flex;
                flex-wrap: wrap;
                gap: 10px;
                margin-top: 16px;
                align-items: center;
                justify-content: space-between;
            }
            .ah-btn-primary {
                min-height: 44px;
                padding: 10px 18px;
                border-radius: 10px;
                border: none;
                background: linear-gradient(135deg, #0284c7, #a855f7);
                color: #fff;
                font-weight: 700;
                font-size: 0.92rem;
                cursor: pointer;
            }
            .ah-btn-secondary {
                min-height: 44px;
                padding: 10px 16px;
                border-radius: 10px;
                border: 1px solid rgba(255, 255, 255, 0.2);
                background: rgba(255, 255, 255, 0.06);
                color: #e2e8f0;
                font-weight: 600;
                font-size: 0.88rem;
                cursor: pointer;
            }
            .ah-btn-primary:focus-visible, .ah-btn-secondary:focus-visible {
                outline: 3px solid #38bdf8;
                outline-offset: 2px;
            }
            /* Native modal dialog rules per Modern Web Guidance */
            dialog.ah-confirm-dialog {
                margin: auto;
                width: min(560px, calc(100vw - 32px));
                max-height: 85vh;
                overflow-y: auto;
                background: #0f172a;
                color: #f8fafc;
                border: 1px solid rgba(56, 189, 248, 0.4);
                border-radius: 20px;
                padding: 24px;
                box-shadow: 0 25px 60px rgba(0, 0, 0, 0.75);
            }
            dialog.ah-confirm-dialog:modal {
                overscroll-behavior: contain;
            }
            dialog.ah-confirm-dialog::backdrop {
                background: rgba(2, 6, 23, 0.78);
                backdrop-filter: blur(8px);
                overflow: hidden;
                overscroll-behavior: contain;
            }
            .ah-dialog-title {
                font-size: 1.25rem;
                font-weight: 700;
                margin-bottom: 8px;
                color: #fff;
            }
            .ah-dialog-summary {
                display: flex;
                flex-direction: column;
                gap: 8px;
                margin: 14px 0;
                max-height: 45vh;
                overflow-y: auto;
            }
            .ah-dialog-row {
                display: flex;
                justify-content: space-between;
                gap: 12px;
                padding: 8px 10px;
                background: rgba(30, 41, 59, 0.7);
                border-radius: 8px;
                font-size: 0.86rem;
            }
            .ah-dialog-actions {
                display: flex;
                justify-content: flex-end;
                gap: 10px;
                margin-top: 18px;
            }
        `;
        document.head.appendChild(style);
    }

    function ensureConfirmDialog() {
        let dialog = document.getElementById("autohire-autofill-confirm-dialog");
        if (dialog) return dialog;
        dialog = document.createElement("dialog");
        dialog.id = "autohire-autofill-confirm-dialog";
        dialog.className = "ah-confirm-dialog";
        dialog.setAttribute("aria-labelledby", "ah-dialog-heading");
        dialog.innerHTML = `
            <h1 id="ah-dialog-heading" class="ah-dialog-title">Confirm Profile Auto-Fill</h1>
            <p id="ah-dialog-desc" style="font-size:0.9rem; color:#94a3b8; line-height:1.5;">
                Review the verified values below before updating your profile. Existing fields will never be overwritten with empty values.
            </p>
            <div id="ah-dialog-summary" class="ah-dialog-summary"></div>
            <form method="dialog" class="ah-dialog-actions">
                <button type="submit" value="cancel" class="ah-btn-secondary" autofocus>Cancel</button>
                <button type="submit" value="confirm" class="ah-btn-primary">Confirm &amp; Apply</button>
            </form>
        `;
        document.body.appendChild(dialog);
        return dialog;
    }

    function openConfirmModal(mergeSummary) {
        return new Promise((resolve) => {
            const dialog = ensureConfirmDialog();
            const summaryEl = document.getElementById("ah-dialog-summary");
            const appliedEntries = Object.entries(mergeSummary.applied || {}).filter(([k, v]) => {
                if (Array.isArray(v)) return v.length > 0;
                return String(v || "").trim() !== "";
            });

            let html = "";
            if (appliedEntries.length === 0) {
                html += `<div class="ah-dialog-row"><span>No new verified fields to apply. Missing/uncertain fields remain empty.</span></div>`;
            } else {
                appliedEntries.forEach(([key, val]) => {
                    const displayVal = Array.isArray(val) ? `${val.length} verified item(s)` : String(val);
                    html += `<div class="ah-dialog-row"><strong style="color:#38bdf8;">${escapeHtml(key)}</strong><span>${escapeHtml(displayVal)}</span></div>`;
                });
            }

            if (mergeSummary.preservedExisting && mergeSummary.preservedExisting.length > 0) {
                html += `<div style="margin-top:8px; font-size:0.8rem; color:#cbd5e1; font-weight:700;">Preserved Existing Profile Values:</div>`;
                mergeSummary.preservedExisting.forEach(item => {
                    html += `<div class="ah-dialog-row"><span>${escapeHtml(item.label)}</span><span style="color:#4ade80;">Kept: ${escapeHtml(item.value)}</span></div>`;
                });
            }

            summaryEl.innerHTML = html;

            const onClose = () => {
                const choice = dialog.returnValue;
                dialog.returnValue = "";
                dialog.removeEventListener("close", onClose);
                resolve(choice === "confirm");
            };
            dialog.addEventListener("close", onClose);
            dialog.showModal();
        });
    }

    /**
     * Mount interactive extraction review UI into `containerEl`.
     */
    function createReviewController(config) {
        injectStylesOnce();
        const container = typeof config.container === "string"
            ? document.querySelector(config.container)
            : config.container;

        let latestResult = null;
        let userConfirmed = false;
        const userDrafts = {};

        function announce(msg) {
            let live = document.getElementById("autohire-review-live");
            if (!live) {
                live = document.createElement("div");
                live.id = "autohire-review-live";
                live.setAttribute("aria-live", "polite");
                live.style.cssText = "position:absolute;clip-path:inset(50%);overflow:hidden;width:1px;height:1px;";
                document.body.appendChild(live);
            }
            live.textContent = msg;
        }

        function getCurrentFormValues() {
            const out = {};
            const map = config.fieldInputs || {};
            Object.entries(map).forEach(([key, idOrEl]) => {
                const el = typeof idOrEl === "string" ? document.getElementById(idOrEl) : idOrEl;
                if (el) out[key] = el.value || "";
            });
            return out;
        }

        function applyMergedToDom(mergeSummary) {
            const map = config.fieldInputs || {};
            Object.entries(mergeSummary.applied || {}).forEach(([key, val]) => {
                if (!map[key]) return;
                const el = typeof map[key] === "string" ? document.getElementById(map[key]) : map[key];
                if (!el || typeof val !== "string" || val.trim() === "") return;

                if (el.tagName === "SELECT") {
                    const target = val.toLowerCase();
                    for (const opt of el.options) {
                        if (opt.value.toLowerCase() === target || opt.value.toLowerCase().includes(target) || target.includes(opt.value.toLowerCase())) {
                            el.value = opt.value;
                            break;
                        }
                    }
                } else {
                    el.value = val;
                }
                el.classList.add("field-auto-populated");
                setTimeout(() => el.classList.remove("field-auto-populated"), 2500);
            });
            if (typeof config.onApplied === "function") {
                config.onApplied(mergeSummary, latestResult);
            }
        }

        function render(parsedResult) {
            latestResult = parsedResult;
            userConfirmed = false;
            Object.keys(userDrafts).forEach(k => delete userDrafts[k]);

            if (!container || !parsedResult) return;

            const allow = Boolean(parsedResult.allow_autofill);
            const docType = (parsedResult.document_type || "other").toUpperCase().replace("_", " ");
            const cand = parsedResult.candidate || {};
            const existingVals = getCurrentFormValues();

            // Pre-populate drafts ONLY from verified high-confidence fields when target field doesn't conflict
            const fieldDefs = [
                { key: "fullName", field: cand.full_name, label: "Full Name", type: "text", autocomplete: "name" },
                { key: "emailAddress", field: cand.email, label: "Email Address", type: "email", autocomplete: "email" },
                { key: "mobileNumber", field: cand.phone, label: "Mobile Number", type: "tel", autocomplete: "tel" },
                { key: "dob", field: cand.dob, label: "Date of Birth", type: "text", autocomplete: "bday" },
                { key: "location", field: cand.location, label: "Location", type: "text", autocomplete: "address-level2" },
                { key: "linkedinProfile", field: cand.linkedin, label: "LinkedIn Profile", type: "url", autocomplete: "url" },
                { key: "githubProfile", field: cand.github, label: "GitHub Profile", type: "url", autocomplete: "url" },
                { key: "leetcodeProfile", field: cand.leetcode, label: "LeetCode Profile (Optional)", type: "url", autocomplete: "url" }
            ];

            const classEvidenceList = Array.isArray(parsedResult.classification_evidence) ? parsedResult.classification_evidence : [];
            const isUncertainDoc = allow && parsedResult.classification_status === "uncertain";
            const autoStatusText = allow
                ? (isUncertainDoc
                    ? "Verification Warning: Potentially valid resume with partial structure — inspect fields carefully before saving."
                    : "Eligible for extraction (Verified fields ready for confirmation).")
                : "Disabled (Non-resume document).";

            let html = `<div class="ah-review-panel" id="ahReviewPanel">`;
            html += `
                <div class="ah-review-header">
                    <div>
                        <div style="font-weight:800; font-size:1.05rem; color:#fff; margin-bottom:4px;">
                            DOCUMENT TYPE: ${escapeHtml(docType)}
                        </div>
                        <div style="font-size:0.84rem; color:#94a3b8; margin-bottom:6px;">
                            <strong>Auto-Fill Status:</strong> ${escapeHtml(autoStatusText)}
                        </div>
                        <div style="font-size:0.82rem; color:#cbd5e1;">
                            ${escapeHtml(parsedResult.document_type_evidence || "")}
                        </div>
                        ${classEvidenceList.length > 0 ? `
                            <div style="margin-top:8px; font-size:0.8rem; color:#94a3b8;">
                                <strong style="color:#e2e8f0;">Classification evidence:</strong>
                                <ul style="margin:4px 0 0 18px; padding:0;">
                                    ${classEvidenceList.map(item => `<li>${escapeHtml(item)}</li>`).join("")}
                                </ul>
                            </div>
                        ` : ""}
                    </div>
                    <span class="ah-doc-type-pill ${allow ? (isUncertainDoc ? "badge-uncertain" : "ah-doc-valid") : "ah-doc-blocked"}">
                        ${allow ? (isUncertainDoc ? "⚠️" : "✅") : "⛔"} Document Type: ${escapeHtml(docType)}
                    </span>
                </div>
            `;

            if (!allow) {
                html += `
                    <div class="ah-alert-banner" role="alert">
                        <strong>Automatic profile filling disabled:</strong>
                        ${escapeHtml(parsedResult.warning_message || "Uploaded file is not a valid resume or CV. Please upload a resume or enter your details manually below.")}
                    </div>
                    <div class="ah-actions-bar">
                        <div style="display:flex; gap:10px; flex-wrap:wrap;">
                            ${typeof config.onRetry === "function" ? `<button type="button" class="ah-btn-secondary" id="ahBtnRetryExtract">🔄 Retry Extraction</button>` : ""}
                            <button type="button" class="ah-btn-secondary" id="ahBtnManualEntry">✏️ Enter Information Manually</button>
                        </div>
                    </div>
                `;
                html += `</div>`;
                container.innerHTML = html;
                container.style.display = "block";
                const retryBtn = document.getElementById("ahBtnRetryExtract");
                if (retryBtn && typeof config.onRetry === "function") {
                    retryBtn.addEventListener("click", () => config.onRetry());
                }
                const manualBtn = document.getElementById("ahBtnManualEntry");
                if (manualBtn) {
                    manualBtn.addEventListener("click", () => {
                        const firstInputId = Object.values(config.fieldInputs || {})[0];
                        const firstEl = typeof firstInputId === "string" ? document.getElementById(firstInputId) : firstInputId;
                        if (firstEl) firstEl.focus();
                    });
                }
                announce(`Automatic profile filling disabled. Document identified as ${docType}.`);
                return;
            }

            if (isUncertainDoc) {
                html += `
                    <div class="ah-alert-banner" style="background:rgba(234,179,8,0.12); border-color:rgba(234,179,8,0.45); color:#fde047;" role="status">
                        <strong>⚠️ Verification Warning:</strong>
                        ${escapeHtml(parsedResult.warning_message || "Resume classification had partial structural cues. Please inspect and confirm each field.")}
                    </div>
                `;
            }

            // Render field cards with evidence, confidence, ambiguity resolution, and inline correction
            html += `<div class="ah-fields-grid">`;
            fieldDefs.forEach(def => {
                const f = def.field || {};
                const meta = statusMeta(f);
                const isUncertain = f.confidence_level === "medium" || f.status === "ambiguous";
                const isVerified = f.confidence_level === "high" && Boolean(f.value);
                const cardCls = isUncertain ? "is-uncertain" : (isVerified ? "is-verified" : "is-missing");
                const existingVal = existingVals[def.key] || "";
                const inputId = `ah-review-input-${def.key}`;

                // Prefill draft ONLY if high confidence; leave medium/ambiguous/missing out of auto-apply until user verifies!
                if (isVerified && !existingVal) {
                    userDrafts[def.key] = String(f.value);
                }

                html += `<div class="ah-field-card ${cardCls}" data-review-key="${escapeHtml(def.key)}">`;
                html += `
                    <div class="ah-field-top">
                        <label class="ah-field-label" for="${escapeHtml(inputId)}">${escapeHtml(def.label)}</label>
                        <span class="ah-status-badge ${meta.cls}">${meta.icon} ${escapeHtml(meta.label)}</span>
                    </div>
                `;

                if (f.status === "ambiguous" && Array.isArray(f.candidates) && f.candidates.length > 0) {
                    html += `<fieldset class="ah-radio-group"><legend class="ah-evidence-box" style="width:100%;margin-bottom:4px;">Multiple candidates found — select the correct one:</legend>`;
                    f.candidates.forEach((candItem, cIdx) => {
                        const radioId = `ah-cand-${def.key}-${cIdx}`;
                        html += `
                            <label class="ah-radio-option" for="${escapeHtml(radioId)}">
                                <input type="radio" id="${escapeHtml(radioId)}" name="ah-choice-${escapeHtml(def.key)}" value="${escapeHtml(candItem.value)}" data-target-key="${escapeHtml(def.key)}">
                                <span>
                                    <strong>${escapeHtml(candItem.value)}</strong><br>
                                    <span style="font-size:0.75rem; color:#94a3b8;">${escapeHtml(candItem.source_section || "")}: ${escapeHtml(candItem.evidence || "")}</span>
                                </span>
                            </label>
                        `;
                    });
                    html += `</fieldset>`;
                }

                const initialShownValue = isVerified ? String(f.value) : (f.confidence_level === "medium" && f.value ? String(f.value) : "");
                const placeholderText = f.confidence_level === "medium" && f.value
                    ? `Suggested: ${f.value} (verify to apply)`
                    : (existingVal ? `Current profile: ${existingVal}` : `Missing — enter ${def.label.toLowerCase()} manually`);

                html += `
                    <input
                        id="${escapeHtml(inputId)}"
                        type="${escapeHtml(def.type)}"
                        class="ah-field-input"
                        data-draft-key="${escapeHtml(def.key)}"
                        value="${escapeHtml(isVerified ? initialShownValue : "")}"
                        placeholder="${escapeHtml(placeholderText)}"
                        autocomplete="${escapeHtml(def.autocomplete)}"
                    >
                `;

                if (f.confidence_level === "medium" && f.value) {
                    html += `
                        <button type="button" class="ah-btn-secondary" style="min-height:36px; padding:6px 10px; font-size:0.8rem;" data-accept-suggestion="${escapeHtml(def.key)}" data-suggestion-val="${escapeHtml(f.value)}">
                            🔎 Verify &amp; Use "${escapeHtml(f.value)}"
                        </button>
                    `;
                }

                if (existingVal && isVerified && existingVal !== f.value) {
                    html += `<div style="font-size:0.76rem; color:#fde047;">ℹ️ Existing profile value "${escapeHtml(existingVal)}" will be kept unless you confirm replacement.</div>`;
                }

                html += `
                    <div class="ah-evidence-box">
                        <strong>Section:</strong> ${escapeHtml(f.source_section || "None")}<br>
                        <strong>Evidence:</strong> ${escapeHtml(f.evidence || "Not found in document")}
                    </div>
                `;
                html += `</div>`;
            });
            html += `</div>`;

            // Structured sections: Skills, Education, Experience, Projects, Certifications, Soft Skills, Achievements, Languages, Interests
            const skills = Array.isArray(parsedResult.skills) ? parsedResult.skills : [];
            const edu = Array.isArray(parsedResult.education) ? parsedResult.education : [];
            const exp = Array.isArray(parsedResult.experience) ? parsedResult.experience : [];
            const projs = Array.isArray(parsedResult.projects) ? parsedResult.projects : [];
            const certs = Array.isArray(parsedResult.certifications) ? parsedResult.certifications : [];
            const softSkills = Array.isArray(parsedResult.soft_skills) ? parsedResult.soft_skills : [];
            const achievements = Array.isArray(parsedResult.achievements) ? parsedResult.achievements : [];
            const languages = Array.isArray(parsedResult.languages) ? parsedResult.languages : [];
            const interests = Array.isArray(parsedResult.interests) ? parsedResult.interests : [];
            const excluded = Array.isArray(parsedResult.excluded_entities) ? parsedResult.excluded_entities : [];

            html += `<div class="ah-section-grid">`;
            html += `
                <div class="ah-subpanel">
                    <h4>💻 Verified Technical Skills (${skills.length})</h4>
                    ${skills.length ? `<ul class="ah-item-list">${skills.slice(0, 16).map(s => `<li><strong>${escapeHtml(s.name)}</strong> (${escapeHtml(s.category)}) — <span style="color:#94a3b8;">${escapeHtml(s.source_section)}</span></li>`).join("")}</ul>` : `<p style="font-size:0.82rem; color:#94a3b8;">No technical skills detected.</p>`}
                </div>
                <div class="ah-subpanel">
                    <h4>🎓 Education (${edu.length})</h4>
                    ${edu.length ? `<ul class="ah-item-list">${edu.map(e => `<li><strong>${escapeHtml(e.degree || "Degree")}</strong>${e.department ? ` (${escapeHtml(e.department)})` : ""}<br>${escapeHtml(e.institution || "Institution not specified")}${e.graduation_year ? ` • ${escapeHtml(e.graduation_year)}` : ""}${e.cgpa ? ` • CGPA/Score: ${escapeHtml(e.cgpa)}` : ""}</li>`).join("")}</ul>` : `<p style="font-size:0.82rem; color:#94a3b8;">No education entries detected.</p>`}
                </div>
                <div class="ah-subpanel">
                    <h4>💼 Work Experience (${exp.length})</h4>
                    ${exp.length ? `<ul class="ah-item-list">${exp.map(ex => `<li><strong>${escapeHtml(ex.job_title || "Role")}</strong>${ex.organization ? ` at ${escapeHtml(ex.organization)}` : ""}${ex.employment_period ? ` (${escapeHtml(ex.employment_period)})` : ""}</li>`).join("")}</ul>` : `<p style="font-size:0.82rem; color:#94a3b8;">No employer work experience entries detected.</p>`}
                </div>
                <div class="ah-subpanel">
                    <h4>🚀 Projects (${projs.length})</h4>
                    ${projs.length ? `<ul class="ah-item-list">${projs.map(p => `<li><strong>${escapeHtml(p.title)}</strong>${p.tech_stack && p.tech_stack.length ? `<br><span style="color:#38bdf8;">Stack: ${escapeHtml(p.tech_stack.join(", "))}</span>` : ""}</li>`).join("")}</ul>` : `<p style="font-size:0.82rem; color:#94a3b8;">No projects detected.</p>`}
                </div>
                <div class="ah-subpanel">
                    <h4>📜 Certifications (${certs.length})</h4>
                    ${certs.length ? `<ul class="ah-item-list">${certs.map(c => `<li>${escapeHtml(typeof c === "string" ? c : c.name)}</li>`).join("")}</ul>` : `<p style="font-size:0.82rem; color:#94a3b8;">No certifications detected.</p>`}
                </div>
                ${(softSkills.length || achievements.length || languages.length || interests.length) ? `
                <div class="ah-subpanel">
                    <h4>🌟 Additional Profile Details</h4>
                    <ul class="ah-item-list">
                        ${softSkills.length ? `<li><strong>Soft Skills:</strong> ${escapeHtml(softSkills.join(", "))}</li>` : ""}
                        ${achievements.length ? `<li><strong>Achievements:</strong> ${escapeHtml(achievements.join(" | "))}</li>` : ""}
                        ${languages.length ? `<li><strong>Languages:</strong> ${escapeHtml(languages.join(", "))}</li>` : ""}
                        ${interests.length ? `<li><strong>Interests:</strong> ${escapeHtml(interests.join(", "))}</li>` : ""}
                    </ul>
                </div>` : ""}
            `;
            html += `</div>`;

            if (excluded.length > 0) {
                html += `
                    <details style="margin-top:12px; background:rgba(15,23,42,0.7); border:1px solid rgba(255,255,255,0.1); border-radius:10px; padding:10px 14px;">
                        <summary style="cursor:pointer; font-size:0.85rem; font-weight:700; color:#cbd5e1;">
                            🛡️ Excluded Non-Candidate Entities (${excluded.length}) — click to inspect why they were rejected
                        </summary>
                        <ul class="ah-item-list" style="margin-top:8px;">
                            ${excluded.slice(0, 10).map(ex => `<li><strong>${escapeHtml(ex.value)}</strong> (${escapeHtml(ex.field_category)}): ${escapeHtml(ex.reason)}</li>`).join("")}
                        </ul>
                    </details>
                `;
            }

            html += `
                <div class="ah-actions-bar">
                    <div style="font-size:0.84rem; color:#94a3b8;" id="ahConfirmStatusText">
                        ⏳ Review fields above and confirm before applying to your saved profile.
                    </div>
                    <div style="display:flex; gap:10px; flex-wrap:wrap;">
                        <button type="button" class="ah-btn-secondary" id="ahBtnManualFocus">✏️ Enter Manually</button>
                        <button type="button" class="ah-btn-primary" id="ahBtnConfirmApply">✅ Review &amp; Confirm Auto-Fill</button>
                    </div>
                </div>
            `;
            html += `</div>`;

            container.innerHTML = html;
            container.style.display = "block";

            // Bind inline inputs, candidate radios, suggestion buttons, and confirmation dialog
            container.querySelectorAll("[data-draft-key]").forEach(input => {
                input.addEventListener("input", () => {
                    const k = input.getAttribute("data-draft-key");
                    userDrafts[k] = input.value.trim();
                    userConfirmed = false;
                });
            });

            container.querySelectorAll("input[type='radio'][data-target-key]").forEach(radio => {
                radio.addEventListener("change", () => {
                    const k = radio.getAttribute("data-target-key");
                    userDrafts[k] = radio.value;
                    const box = document.getElementById(`ah-review-input-${k}`);
                    if (box) box.value = radio.value;
                    userConfirmed = false;
                });
            });

            container.querySelectorAll("[data-accept-suggestion]").forEach(btn => {
                btn.addEventListener("click", () => {
                    const k = btn.getAttribute("data-accept-suggestion");
                    const v = btn.getAttribute("data-suggestion-val") || "";
                    userDrafts[k] = v;
                    const box = document.getElementById(`ah-review-input-${k}`);
                    if (box) {
                        box.value = v;
                        box.focus();
                    }
                    btn.textContent = "✅ Verified for Apply";
                    userConfirmed = false;
                });
            });

            const btnManual = document.getElementById("ahBtnManualFocus");
            if (btnManual) {
                btnManual.addEventListener("click", () => {
                    const firstInputId = Object.values(config.fieldInputs || {})[0];
                    const firstEl = typeof firstInputId === "string" ? document.getElementById(firstInputId) : firstInputId;
                    if (firstEl) firstEl.focus();
                });
            }

            const btnConfirm = document.getElementById("ahBtnConfirmApply");
            if (btnConfirm) {
                btnConfirm.addEventListener("click", async () => {
                    const merged = computeSafeProfileMerge(getCurrentFormValues(), latestResult, userDrafts);
                    const ok = await openConfirmModal(merged);
                    if (ok) {
                        userConfirmed = true;
                        applyMergedToDom(merged);
                        const statusEl = document.getElementById("ahConfirmStatusText");
                        if (statusEl) {
                            statusEl.innerHTML = `<strong style="color:#4ade80;">✅ Confirmed &amp; applied to profile form. Review or save when ready.</strong>`;
                        }
                        announce("Verified resume fields applied to profile form.");
                    }
                });
            }

            announce(`Resume parsed as ${docType}. Review extracted fields and evidence.`);
        }

        async function ensureConfirmedBeforeSave() {
            if (!latestResult || !latestResult.allow_autofill || userConfirmed) {
                return true;
            }
            const merged = computeSafeProfileMerge(getCurrentFormValues(), latestResult, userDrafts);
            const ok = await openConfirmModal(merged);
            if (ok) {
                userConfirmed = true;
                applyMergedToDom(merged);
                return true;
            }
            return false;
        }

        return {
            render,
            ensureConfirmedBeforeSave,
            getLatestResult: () => latestResult,
            isConfirmed: () => userConfirmed
        };
    }

    return {
        computeSafeProfileMerge,
        createReviewController
    };
});
