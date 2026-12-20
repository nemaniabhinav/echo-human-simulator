const GEMINI_API_BASE = 'https://generativelanguage.googleapis.com/v1beta';
const ALLOWED_ROLES = ['Civilian', 'Coordinator', 'Witness'];
const PREFERRED_MODELS = [
  'gemini-4-hydrogen',
  'gemini-3.5-flash-lite',
  'gemini-3.8-flash',
  'gemini-3.6-flash',
  'gemini-4-argon',
  'gemini-3.1-flash-lite',
  'gemini-3-flash-preview',
  'gemini-4-neon',
  'gemini-4-carbon',
  'gemini-3.1-pro-preview',
  'gemini-2.5-flash-lite',
];
const EXCLUDED_MODEL_RE = /(?:^|[-/])(tts|image|transcribe|live|omni|embedding|aqa|bisect|robotics|genie|lyria|veo|imagen|decision|nano-banana)(?:$|[-/])/i;
const LEGACY_UNSUPPORTED_RE = /^gemini-(?:1\.|2\.0|2\.5-(?:flash|pro)(?:$|-preview))/i;
const MODEL_CACHE_TTL_MS = 5 * 60 * 1000;
const DISCOVERY_TIMEOUT_MS = 2000;
const REQUEST_TIMEOUT_MS = 4500;
const TOTAL_BUDGET_MS = 9200;
const MAX_MODEL_ATTEMPTS = 4;
const RETRYABLE_UPSTREAM_STATUSES = new Set([404, 429, 500, 502, 503, 504]);

let cachedModels = null;

function clearModelCache() {
  cachedModels = null;
}

function demoteModelInCache(modelId) {
  if (!cachedModels || !Array.isArray(cachedModels.models)) return;
  const idx = cachedModels.models.indexOf(modelId);
  if (idx !== -1 && cachedModels.models.length > 1) {
    cachedModels.models.splice(idx, 1);
    cachedModels.models.push(modelId);
  }
}

function sanitizeErrorText(text, apiKey) {
  let sanitized = typeof text === 'string' ? text : '';
  if (apiKey) {
    sanitized = sanitized.split(apiKey).join('[REDACTED]');
  }
  sanitized = sanitized.replace(/AIza[0-9A-Za-z_-]{20,}/g, '[REDACTED_KEY]');
  return sanitized.slice(0, 1000);
}

function extractProviderErrorMessage(rawBody, apiKey) {
  const sanitized = sanitizeErrorText(rawBody, apiKey);
  try {
    const parsed = JSON.parse(sanitized);
    const msg = parsed?.error?.message;
    const status = parsed?.error?.status;
    if (msg && status) return `${status}: ${msg}`;
    if (msg) return msg;
  } catch {
    // Non-JSON upstream error body; fall back to sanitized text.
  }
  return sanitized;
}

async function fetchWithTimeout(url, options, timeoutMs) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await fetch(url, { ...options, signal: controller.signal });
  } finally {
    clearTimeout(timer);
  }
}

function rankModels(modelIds) {
  const unique = [...new Set(modelIds)];
  const preferredOrder = new Map(PREFERRED_MODELS.map((id, idx) => [id, idx]));

  return unique.sort((a, b) => {
    const rankA = preferredOrder.has(a) ? preferredOrder.get(a) : Number.MAX_SAFE_INTEGER;
    const rankB = preferredOrder.has(b) ? preferredOrder.get(b) : Number.MAX_SAFE_INTEGER;
    if (rankA !== rankB) return rankA - rankB;

    const gen4A = a.startsWith('gemini-4-') ? 0 : a.startsWith('gemini-3') ? 1 : 2;
    const gen4B = b.startsWith('gemini-4-') ? 0 : b.startsWith('gemini-3') ? 1 : 2;
    if (gen4A !== gen4B) return gen4A - gen4B;

    return a.localeCompare(b);
  });
}

async function discoverCandidateModels(apiKey) {
  if (cachedModels && Date.now() < cachedModels.expiresAt) {
    return { models: cachedModels.models.slice(), authErrorStatus: null, discovered: true };
  }

  try {
    const res = await fetchWithTimeout(
      `${GEMINI_API_BASE}/models?pageSize=100`,
      {
        method: 'GET',
        headers: { 'x-goog-api-key': apiKey },
      },
      DISCOVERY_TIMEOUT_MS
    );

    if (!res.ok) {
      const bodyText = await res.text();
      const details = extractProviderErrorMessage(bodyText, apiKey);
      console.error(`[ECHO] Model discovery returned HTTP ${res.status}: ${details}`);
      if (res.status === 401 || res.status === 403) {
        return { models: [], authErrorStatus: res.status, discovered: false };
      }
      return {
        models: PREFERRED_MODELS.slice(0, MAX_MODEL_ATTEMPTS),
        authErrorStatus: null,
        discovered: false,
      };
    }

    const data = await res.json();
    const eligible = (Array.isArray(data?.models) ? data.models : [])
      .filter(
        (m) =>
          Array.isArray(m?.supportedGenerationMethods) &&
          m.supportedGenerationMethods.includes('generateContent')
      )
      .map((m) => String(m.name || '').replace(/^models\//, ''))
      .filter(
        (id) =>
          id &&
          /^gemini-/i.test(id) &&
          !EXCLUDED_MODEL_RE.test(id) &&
          !LEGACY_UNSUPPORTED_RE.test(id)
      );

    const ranked = rankModels(eligible);
    if (ranked.length > 0) {
      console.info(
        `[ECHO] Discovered ${ranked.length} generateContent models; top: ${ranked.slice(0, 5).join(', ')}`
      );
      cachedModels = { models: ranked, expiresAt: Date.now() + MODEL_CACHE_TTL_MS };
      return { models: ranked.slice(), authErrorStatus: null, discovered: true };
    }

    console.warn('[ECHO] Model discovery found no matching Gemini text models; using defaults.');
  } catch (err) {
    console.warn(
      '[ECHO] Model discovery failed:',
      sanitizeErrorText(err?.message || 'Unknown error', apiKey)
    );
  }

  return {
    models: PREFERRED_MODELS.slice(0, MAX_MODEL_ATTEMPTS),
    authErrorStatus: null,
    discovered: false,
  };
}

function sanitizeHistory(rawHistory) {
  if (!Array.isArray(rawHistory)) return [];
  return rawHistory
    .slice(-10)
    .filter(
      (turn) =>
        turn &&
        (turn.role === 'user' || turn.role === 'model') &&
        typeof turn.text === 'string' &&
        turn.text.trim().length > 0 &&
        turn.text.length <= 2000
    )
    .map((turn) => ({
      role: turn.role,
      parts: [{ text: turn.text.trim() }],
    }));
}

function buildGenerateContentBody(role, message, model, includeThinkingConfig, history = []) {
  const generationConfig = { maxOutputTokens: 1024 };
  if (includeThinkingConfig && /^gemini-[34]/i.test(model)) {
    generationConfig.thinkingConfig = { thinkingLevel: 'LOW' };
  }

  return {
    systemInstruction: {
      parts: [
        {
          text:
            'You are strictly the ' +
            role +
            ' in a fictional flood preparedness training exercise. Always respond solely in character as the ' +
            role +
            ' and never adopt another character\'s role. Give concise responses, and do not present this as real emergency advice.',
        },
      ],
    },
    contents: [...history, { role: 'user', parts: [{ text: message }] }],
    generationConfig,
  };
}

function extractReplyText(data) {
  const parts = data?.candidates?.[0]?.content?.parts;
  if (!Array.isArray(parts)) return '';
  return parts
    .filter((part) => !part?.thought && typeof part?.text === 'string')
    .map((part) => part.text)
    .join(' ')
    .trim();
}

function parseRequestBody(rawBody) {
  if (rawBody == null) return {};
  if (typeof rawBody === 'string') {
    if (!rawBody.trim()) return {};
    return JSON.parse(rawBody);
  }
  if (typeof rawBody === 'object') return rawBody;
  return null;
}

async function handler(req, res) {
  if (req.method !== 'POST') {
    res.setHeader('Allow', 'POST');
    return res.status(405).json({ error: 'Method not allowed' });
  }

  let body;
  try {
    body = parseRequestBody(req.body);
  } catch {
    return res.status(400).json({ error: 'Invalid JSON' });
  }

  const { message, role, history: rawHistory } = body || {};
  const trimmedMessage = typeof message === 'string' ? message.trim() : '';
  if (
    !trimmedMessage ||
    message.length > 1000 ||
    !ALLOWED_ROLES.includes(role)
  ) {
    return res.status(400).json({ error: 'Invalid input' });
  }
  const history = sanitizeHistory(rawHistory);

  const apiKey = typeof process.env.GEMINI_API_KEY === 'string' ? process.env.GEMINI_API_KEY.trim() : '';
  if (!apiKey) {
    console.error('[ECHO] GEMINI_API_KEY is not configured in this deployment.');
    return res.status(503).json({ error: 'AI not configured' });
  }

  const startedAt = Date.now();
  let stage = 'discovery';
  let currentModel = null;
  let lastStatus = 502;
  let timedOut = false;

  try {
    const discovery = await discoverCandidateModels(apiKey);
    if (discovery.authErrorStatus) {
      return res.status(502).json({
        error: 'AI service unavailable',
      });
    }

    const candidatesToTry = discovery.models.slice(0, MAX_MODEL_ATTEMPTS);
    stage = 'generate';

    for (const model of candidatesToTry) {
      currentModel = model;
      let includeThinkingConfig = true;

      for (let attempt = 0; attempt < 2; attempt++) {
        const remainingMs = TOTAL_BUDGET_MS - (Date.now() - startedAt);
        if (remainingMs < 1000) {
          timedOut = true;
          break;
        }

        const timeoutMs = Math.min(REQUEST_TIMEOUT_MS, remainingMs);
        let upstream;
        try {
          upstream = await fetchWithTimeout(
            `${GEMINI_API_BASE}/models/${encodeURIComponent(model)}:generateContent`,
            {
              method: 'POST',
              headers: {
                'Content-Type': 'application/json',
                'x-goog-api-key': apiKey,
              },
              body: JSON.stringify(
                buildGenerateContentBody(role, trimmedMessage, model, includeThinkingConfig, history)
              ),
            },
            timeoutMs
          );
        } catch (fetchErr) {
          const isAbort = fetchErr?.name === 'AbortError';
          console.error(
            `[ECHO] Gemini request (${model}) ${isAbort ? 'timed out' : 'failed'}:`,
            sanitizeErrorText(fetchErr?.message || 'Network error', apiKey)
          );
          if (isAbort) timedOut = true;
          demoteModelInCache(model);
          break;
        }

        if (upstream.ok) {
          const data = await upstream.json();
          if (data?.promptFeedback?.blockReason && !data?.candidates?.length) {
            console.error('[ECHO] Prompt blocked by Gemini:', data.promptFeedback.blockReason);
            return res.status(400).json({ error: 'Message could not be processed' });
          }

          const reply = extractReplyText(data);
          if (!reply) {
            console.error(
              '[ECHO] Gemini returned no usable text. Model:',
              model,
              'Finish reason:',
              data?.candidates?.[0]?.finishReason || 'unknown'
            );
            return res.status(502).json({ error: 'AI returned no response' });
          }

          return res.status(200).json({ reply, role });
        }

        const errorBody = await upstream.text();
        const details = extractProviderErrorMessage(errorBody, apiKey);
        lastStatus = upstream.status;
        timedOut = false;
        console.error(`[ECHO] Gemini API (${model}) returned HTTP ${upstream.status}: ${details}`);

        if (
          upstream.status === 400 &&
          includeThinkingConfig &&
          /thinking/i.test(details)
        ) {
          includeThinkingConfig = false;
          continue;
        }

        if (upstream.status === 401 || upstream.status === 403) {
          return res.status(502).json({
            error: 'AI service unavailable',
          });
        }

        if (RETRYABLE_UPSTREAM_STATUSES.has(upstream.status)) {
          if (upstream.status === 404) clearModelCache();
          else demoteModelInCache(model);
          break;
        }

        return res.status(502).json({
          error: 'AI unavailable',
        });
      }

      if (TOTAL_BUDGET_MS - (Date.now() - startedAt) < 1000) {
        break;
      }
    }

    if (timedOut) {
      return res.status(504).json({
        error: 'AI request timed out. Please try again.',
      });
    }

    if (lastStatus === 429) {
      return res.status(429).json({
        error: 'AI is temporarily rate-limited. Please try again shortly.',
      });
    }

    return res.status(502).json({
      error: 'AI unavailable',
    });
  } catch (error) {
    const isTimeout = error?.name === 'AbortError';
    console.error(
      '[ECHO] Gemini request failed:',
      sanitizeErrorText(error?.message || 'Unknown server error', apiKey)
    );
    return res.status(isTimeout ? 504 : 502).json({
      error: isTimeout ? 'AI request timed out. Please try again.' : 'AI unavailable',
    });
  }
}

module.exports = handler;
module.exports._internal = {
  clearModelCache,
  demoteModelInCache,
  discoverCandidateModels,
  extractReplyText,
  rankModels,
  sanitizeErrorText,
  sanitizeHistory,
};
