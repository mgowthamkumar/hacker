const path = require("path");
const zlib = require("zlib");
const { pathToFileURL } = require("url");
const JSZip = require("jszip");

let cachedPdfJs = null;

/**
 * Load pdfjs-dist lazily and bind workerSrc + standardFontDataUrl via require.resolve
 * so Vercel's @vercel/nft file tracer bundles the worker and standard font assets.
 */
async function loadPdfJs() {
    if (cachedPdfJs) return cachedPdfJs;

    const pdfjs = await import("pdfjs-dist/legacy/build/pdf.mjs");
    try {
        const workerPath = require.resolve("pdfjs-dist/legacy/build/pdf.worker.mjs");
        pdfjs.GlobalWorkerOptions.workerSrc = pathToFileURL(workerPath).href;
    } catch (_) {
        // Ignore if worker path resolution is unavailable; pdf.js falls back cleanly.
    }
    cachedPdfJs = pdfjs;
    return cachedPdfJs;
}

function resolveStandardFontDataUrl() {
    try {
        const pkgDir = path.dirname(require.resolve("pdfjs-dist/package.json"));
        return pathToFileURL(path.join(pkgDir, "standard_fonts") + path.sep).href;
    } catch (_) {
        return undefined;
    }
}

/**
 * Decode basic XML/HTML character entities from OOXML text runs.
 */
function decodeXmlEntities(text) {
    return String(text || "")
        .replace(/&amp;/g, "&")
        .replace(/&lt;/g, "<")
        .replace(/&gt;/g, ">")
        .replace(/&quot;/g, "\"")
        .replace(/&apos;/g, "'")
        .replace(/&#(\d+);/g, (_, code) => {
            const n = Number.parseInt(code, 10);
            return Number.isFinite(n) ? String.fromCodePoint(n) : "";
        })
        .replace(/&#x([0-9a-fA-F]+);/g, (_, hex) => {
            const n = Number.parseInt(hex, 16);
            return Number.isFinite(n) ? String.fromCodePoint(n) : "";
        });
}

/**
 * Merge nearby tokens sharing a horizontal row and reconstruct clean reading order
 * across single-column or multi-column (e.g., two-column) PDF layouts.
 */
function groupTokensIntoLines(tokens) {
    if (!tokens || tokens.length === 0) return [];
    const sorted = [...tokens].sort((a, b) => (a.yTop - b.yTop) || (a.x0 - b.x0));

    const rows = [];
    for (const tok of sorted) {
        const tol = Math.max(4.0, Math.min(tok.height, 14) * 0.48);
        const lastRow = rows[rows.length - 1];
        if (lastRow && Math.abs(tok.yTop - lastRow.yRef) <= tol) {
            lastRow.tokens.push(tok);
            lastRow.yRef = (lastRow.yRef * (lastRow.tokens.length - 1) + tok.yTop) / lastRow.tokens.length;
        } else {
            rows.push({ yRef: tok.yTop, tokens: [tok] });
        }
    }

    return rows.map(row => {
        row.tokens.sort((a, b) => a.x0 - b.x0);
        let line = "";
        let prevEnd = null;
        for (const t of row.tokens) {
            const piece = t.text.trim();
            if (!piece) continue;
            if (prevEnd !== null) {
                const gap = t.x0 - prevEnd;
                const needsSpace = gap > Math.max(1.5, t.height * 0.16);
                if (needsSpace && !line.endsWith(" ")) {
                    line += " ";
                }
            }
            line += piece;
            prevEnd = Math.max(prevEnd || 0, t.x1);
        }
        return {
            yTop: row.yRef,
            text: line.trim()
        };
    }).filter(r => r.text.length > 0);
}

/**
 * Detect whether positioned tokens on a PDF page form two side-by-side columns
 * separated by a vertical whitespace corridor, and emit lines in reading order:
 * top banners -> full left column -> full right column -> bottom banners.
 */
function reconstructPageLayoutText(tokens, pageWidth, pageHeight) {
    if (!tokens || tokens.length === 0) {
        return { text: "", columnCount: 1 };
    }

    // First build local horizontal segments on rows so wide spans don't obscure columns
    const sorted = [...tokens].sort((a, b) => (a.yTop - b.yTop) || (a.x0 - b.x0));
    const segments = [];
    const rows = [];
    for (const tok of sorted) {
        const tol = Math.max(4.0, Math.min(tok.height, 14) * 0.45);
        const lastRow = rows[rows.length - 1];
        if (lastRow && Math.abs(tok.yTop - lastRow.yRef) <= tol) {
            lastRow.tokens.push(tok);
        } else {
            rows.push({ yRef: tok.yTop, tokens: [tok] });
        }
    }

    for (const row of rows) {
        row.tokens.sort((a, b) => a.x0 - b.x0);
        let cur = null;
        for (const tok of row.tokens) {
            if (!cur) {
                cur = { ...tok };
            } else {
                const gap = tok.x0 - cur.x1;
                // Only merge tokens within normal word/phrase spacing, NOT across column gutters
                if (gap <= Math.max(16, pageWidth * 0.032)) {
                    cur.text = (gap > 1.5 ? `${cur.text} ${tok.text}` : `${cur.text}${tok.text}`).trim();
                    cur.x1 = Math.max(cur.x1, tok.x1);
                    cur.yTop = Math.min(cur.yTop, tok.yTop);
                    cur.yBottom = Math.max(cur.yBottom, tok.yBottom);
                } else {
                    segments.push(cur);
                    cur = { ...tok };
                }
            }
        }
        if (cur) segments.push(cur);
    }

    // Detect widest vertical corridor in the middle band [28% .. 72%] of page width
    const narrowSegments = segments.filter(s => (s.x1 - s.x0) < pageWidth * 0.56);
    const binSize = 2;
    const totalBins = Math.max(1, Math.ceil(pageWidth / binSize));
    const coverage = new Array(totalBins).fill(0);

    for (const seg of narrowSegments) {
        const startBin = Math.max(0, Math.floor(seg.x0 / binSize));
        const endBin = Math.min(totalBins - 1, Math.floor(seg.x1 / binSize));
        for (let b = startBin; b <= endBin; b += 1) {
            coverage[b] += 1;
        }
    }

    const searchStart = Math.floor((pageWidth * 0.28) / binSize);
    const searchEnd = Math.min(totalBins - 1, Math.ceil((pageWidth * 0.72) / binSize));
    let bestRunStart = -1;
    let bestRunLen = 0;
    let curRunStart = -1;
    let curRunLen = 0;

    for (let b = searchStart; b <= searchEnd; b += 1) {
        if (coverage[b] === 0) {
            if (curRunStart === -1) curRunStart = b;
            curRunLen += 1;
            if (curRunLen > bestRunLen) {
                bestRunLen = curRunLen;
                bestRunStart = curRunStart;
            }
        } else {
            curRunStart = -1;
            curRunLen = 0;
        }
    }

    const gutterWidth = bestRunLen * binSize;
    if (bestRunStart !== -1 && gutterWidth >= 10) {
        const splitX = (bestRunStart + bestRunLen / 2) * binSize;
        const leftCandidates = narrowSegments.filter(s => ((s.x0 + s.x1) / 2) < splitX);
        const rightCandidates = narrowSegments.filter(s => ((s.x0 + s.x1) / 2) >= splitX);

        // Require meaningful multi-line content in both columns to avoid false splits on sparse text
        if (leftCandidates.length >= 4 && rightCandidates.length >= 4) {
            const topFull = [];
            const bottomFull = [];
            const leftCol = [];
            const rightCol = [];

            const colBodyTop = Math.min(
                ...leftCandidates.map(s => s.yTop),
                ...rightCandidates.map(s => s.yTop)
            );
            const colBodyBottom = Math.max(
                ...leftCandidates.map(s => s.yBottom),
                ...rightCandidates.map(s => s.yBottom)
            );

            for (const seg of segments) {
                const spansGutter = seg.x0 < (splitX - 6) && seg.x1 > (splitX + 6);
                if (spansGutter) {
                    if (seg.yTop <= colBodyTop + pageHeight * 0.25) {
                        topFull.push(seg);
                    } else if (seg.yTop >= colBodyBottom - pageHeight * 0.15) {
                        bottomFull.push(seg);
                    } else if (((seg.x0 + seg.x1) / 2) < splitX) {
                        leftCol.push(seg);
                    } else {
                        rightCol.push(seg);
                    }
                } else if (((seg.x0 + seg.x1) / 2) < splitX) {
                    leftCol.push(seg);
                } else {
                    rightCol.push(seg);
                }
            }

            if (leftCol.length >= 3 && rightCol.length >= 3) {
                const orderedBlocks = [
                    ...groupTokensIntoLines(topFull),
                    ...groupTokensIntoLines(leftCol),
                    ...groupTokensIntoLines(rightCol),
                    ...groupTokensIntoLines(bottomFull)
                ].map(r => r.text);

                return {
                    text: orderedBlocks.join("\n"),
                    columnCount: 2
                };
            }
        }
    }

    // Fallback single-column layout reconstruction
    const singleLines = groupTokensIntoLines(segments).map(r => r.text);
    return {
        text: singleLines.join("\n"),
        columnCount: 1
    };
}

/**
 * Fallback raw PDF stream decompressor when a PDF lacks complete xref/catalog metadata.
 */
function extractPdfViaZlibFallback(buffer) {
    const latinStr = buffer.toString("latin1");
    const extractedParts = [];
    const streamRe = /stream\r?\n([\s\S]*?)endstream/g;
    let match;

    while ((match = streamRe.exec(latinStr)) !== null) {
        const streamBuf = Buffer.from(match[1], "latin1");
        let decoded = match[1];
        try {
            decoded = zlib.inflateSync(streamBuf).toString("latin1");
        } catch (_) {
            // Stream was uncompressed or uses another filter; parse as-is.
        }

        const tjMatches = decoded.match(/\(([^()]*)\)\s*T[jJ]/g) || [];
        for (const item of tjMatches) {
            const inner = item.replace(/^\(|\)\s*T[jJ]$/g, "").replace(/\\([()\\])/g, "$1");
            if (/[A-Za-z0-9]/.test(inner)) extractedParts.push(inner);
        }

        const tjArrMatches = decoded.match(/\[[^\]]*\]\s*TJ/g) || [];
        for (const arrItem of tjArrMatches) {
            const parts = [];
            const strRe = /\(([^()]*)\)/g;
            let sm;
            while ((sm = strRe.exec(arrItem)) !== null) {
                parts.push(sm[1].replace(/\\([()\\])/g, "$1"));
            }
            const joinedArr = parts.join("").trim();
            if (/[A-Za-z0-9]/.test(joinedArr)) extractedParts.push(joinedArr);
        }
    }

    const linkMatches = latinStr.match(/\/URI\s*\(([^)]+)\)/g) || [];
    for (const uriTag of linkMatches) {
        const cleanUri = uriTag.replace(/^\/URI\s*\(|\)$/g, "").trim();
        if (cleanUri) extractedParts.push(cleanUri);
    }

    return {
        text: extractedParts.join("\n").trim(),
        columnCount: 1,
        method: "node-zlib-fallback",
        links: []
    };
}

/**
 * Parse a PDF buffer in pure Node.js using pdfjs-dist, preserving multi-column order
 * and extracting clickable URI annotations (GitHub, LinkedIn, LeetCode, mailto).
 */
async function extractPdfWithPdfJs(buffer) {
    let task = null;
    let doc = null;
    try {
        const pdfjs = await loadPdfJs();
        const standardFontDataUrl = resolveStandardFontDataUrl();
        task = pdfjs.getDocument({
            data: new Uint8Array(buffer),
            verbosity: 0,
            isEvalSupported: false,
            useSystemFonts: true,
            standardFontDataUrl
        });
        doc = await task.promise;

        const pageTexts = [];
        const collectedLinks = new Set();
        let maxColumnCount = 1;

        for (let pageNo = 1; pageNo <= doc.numPages; pageNo += 1) {
            const page = await doc.getPage(pageNo);
            const viewport = page.getViewport({ scale: 1.0 });
            const textContent = await page.getTextContent();
            const annotations = await page.getAnnotations().catch(() => []);

            const tokens = [];
            for (const item of textContent.items || []) {
                const rawStr = typeof item.str === "string" ? item.str : "";
                const trimmed = rawStr.replace(/\u0000/g, "").trim();
                if (!trimmed) continue;

                const tr = Array.isArray(item.transform) ? item.transform : [1, 0, 0, 1, 0, 0];
                const fontH = Math.max(Math.abs(tr[3] || 0), Math.abs(tr[0] || 0), item.height || 0, 8);
                const x0 = tr[4] || 0;
                const baselineY = tr[5] || 0;
                const yBottom = viewport.height - baselineY;
                const yTop = yBottom - fontH;
                const spanW = Math.max(item.width || 0, trimmed.length * fontH * 0.42);

                tokens.push({
                    x0,
                    x1: x0 + spanW,
                    yTop,
                    yBottom,
                    height: fontH,
                    text: trimmed
                });
            }

            for (const ann of annotations) {
                const rawUrl = ann && (ann.url || ann.unsafeUrl);
                if (typeof rawUrl === "string" && rawUrl.trim()) {
                    collectedLinks.add(rawUrl.trim());
                }
            }

            const pageLayout = reconstructPageLayoutText(tokens, viewport.width, viewport.height);
            maxColumnCount = Math.max(maxColumnCount, pageLayout.columnCount);
            if (pageLayout.text) {
                pageTexts.push(pageLayout.text);
            }
        }

        let combinedText = pageTexts.join("\n\n").trim();
        const links = Array.from(collectedLinks);
        const missingLinks = links.filter(url => {
            const cleaned = url.replace(/^mailto:/i, "").trim();
            return cleaned && !combinedText.toLowerCase().includes(cleaned.toLowerCase());
        });
        if (missingLinks.length > 0) {
            combinedText += "\n" + missingLinks.map(u => u.replace(/^mailto:/i, "")).join("\n");
        }

        if (combinedText.length > 0) {
            return {
                text: combinedText.trim(),
                columnCount: maxColumnCount,
                method: maxColumnCount > 1 ? "node-pdfjs-two-column" : "node-pdfjs-layout",
                links
            };
        }
    } catch (_) {
        // Fall through to FlateDecode zlib extractor
    } finally {
        if (doc && typeof doc.cleanup === "function") {
            await doc.cleanup().catch(() => {});
        }
        if (task && typeof task.destroy === "function") {
            await task.destroy().catch(() => {});
        }
    }

    return extractPdfViaZlibFallback(buffer);
}

/**
 * Extract ordered paragraph/table text from a single OOXML document part.
 */
function parseDocxXmlPart(xmlString) {
    if (!xmlString) return "";
    // Remove OOXML drawings/alternate content noise before parsing paragraphs
    const cleanedXml = xmlString.replace(/<mc:AlternateContent[\s\S]*?<\/mc:AlternateContent>/g, "");

    const extractParagraphText = pXml => {
        const normalized = pXml
            .replace(/<w:tab[^>]*\/>/g, " | ")
            .replace(/<w:br[^>]*\/>/g, "\n");
        const runs = [];
        const tRe = /<w:t(?:\s+[^>]*)?>([\s\S]*?)<\/w:t>/g;
        let tm;
        while ((tm = tRe.exec(normalized)) !== null) {
            runs.push(decodeXmlEntities(tm[1]));
        }
        return runs.join("").replace(/[ \t]+/g, " ").trim();
    };

    const lines = [];
    // Walk top-level body blocks: tables (<w:tbl>) vs paragraphs (<w:p>)
    const blockRe = /<w:tbl\b[\s\S]*?<\/w:tbl>|<w:p\b[\s\S]*?<\/w:p>/g;
    let bm;
    while ((bm = blockRe.exec(cleanedXml)) !== null) {
        const block = bm[0];
        if (block.startsWith("<w:tbl")) {
            const trRe = /<w:tr\b[\s\S]*?<\/w:tr>/g;
            let trm;
            while ((trm = trRe.exec(block)) !== null) {
                const cellTexts = [];
                const tcRe = /<w:tc\b[\s\S]*?<\/w:tc>/g;
                let tcm;
                while ((tcm = tcRe.exec(trm[0])) !== null) {
                    const pLines = [];
                    const pRe = /<w:p\b[\s\S]*?<\/w:p>/g;
                    let pm;
                    while ((pm = pRe.exec(tcm[0])) !== null) {
                        const pt = extractParagraphText(pm[0]);
                        if (pt) pLines.push(pt);
                    }
                    if (pLines.length > 0) {
                        cellTexts.push(pLines.join(" "));
                    }
                }
                if (cellTexts.length > 0) {
                    lines.push(cellTexts.join(" | "));
                }
            }
        } else {
            const pt = extractParagraphText(block);
            if (pt) lines.push(pt);
        }
    }

    return lines.join("\n").trim();
}

/**
 * Extract structured text and embedded hyperlinks from a .docx buffer using JSZip.
 */
async function extractDocxWithJsZip(buffer) {
    try {
        const zip = await JSZip.loadAsync(buffer);
        const xmlFiles = Object.keys(zip.files);
        const headerNames = xmlFiles
            .filter(name => /^word\/header\d*\.xml$/i.test(name))
            .sort();
        const bodyNames = xmlFiles.includes("word/document.xml") ? ["word/document.xml"] : [];
        const orderedParts = [...headerNames, ...bodyNames];

        const sections = [];
        for (const entryName of orderedParts) {
            const fileObj = zip.file(entryName);
            if (!fileObj) continue;
            const xml = await fileObj.async("string");
            const parsed = parseDocxXmlPart(xml);
            if (parsed) sections.push(parsed);
        }

        const relLinks = [];
        const relsEntry = zip.file("word/_rels/document.xml.rels");
        if (relsEntry) {
            const relsXml = await relsEntry.async("string");
            const targetRe = /Target="(mailto:[^"]+|https?:\/\/[^"]+)"/gi;
            let rm;
            while ((rm = targetRe.exec(relsXml)) !== null) {
                relLinks.push(decodeXmlEntities(rm[1]));
            }
        }

        let text = sections.join("\n").trim();
        const missingLinks = relLinks.filter(url => {
            const cleaned = url.replace(/^mailto:/i, "").trim();
            return cleaned && !text.toLowerCase().includes(cleaned.toLowerCase());
        });
        if (missingLinks.length > 0) {
            text += "\n" + missingLinks.map(u => u.replace(/^mailto:/i, "")).join("\n");
        }

        return {
            text: text.trim(),
            columnCount: 1,
            method: "node-jszip-docx",
            links: relLinks
        };
    } catch (_) {
        return {
            text: "",
            columnCount: 1,
            method: "node-docx-failed",
            links: []
        };
    }
}

/**
 * Extract layout-aware text from uploaded resume buffers (.pdf, .docx, .txt, .md) in pure Node.js.
 */
async function extractDocumentTextInNode(buffer, filename = "resume.txt") {
    if (!buffer || !Buffer.isBuffer(buffer) || buffer.length === 0) {
        return { text: "", columnCount: 1, method: "empty-buffer", links: [] };
    }

    const lower = String(filename || "").toLowerCase();
    const isPdf = lower.endsWith(".pdf") || buffer.subarray(0, 4).toString("latin1") === "%PDF";
    if (isPdf) {
        return extractPdfWithPdfJs(buffer);
    }

    const isZipHeader = buffer.subarray(0, 2).toString("latin1") === "PK";
    const isDocx = lower.endsWith(".docx") || isZipHeader;
    if (isDocx) {
        return extractDocxWithJsZip(buffer);
    }

    return {
        text: buffer.toString("utf8").replace(/\u0000/g, "").trim(),
        columnCount: 1,
        method: "node-plain-text",
        links: []
    };
}

module.exports = {
    extractDocumentTextInNode,
    reconstructPageLayoutText,
    groupTokensIntoLines
};
