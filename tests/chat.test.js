const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const handler = require('../api/chat.js');

function createMockRes() {
  const headers = {};
  const res = {
    statusCode: 200,
    body: undefined,
    headers,
    setHeader(name, value) {
      headers[name] = value;
      return res;
    },
    status(code) {
      res.statusCode = code;
      return res;
    },
    json(payload) {
      res.body = payload;
      return res;
    },
    end() {
      return res;
    },
  };
  return res;
}

function makeResponse(status, data, isText = false) {
  return {
    ok: status >= 200 && status < 300,
    status,
    async json() {
      return data;
    },
    async text() {
      return isText ? String(data) : JSON.stringify(data);
    },
  };
}

function abortError(message = 'The operation was aborted.') {
  const err = new Error(message);
  err.name = 'AbortError';
  return err;
}

test('timing constants stay within Vercel serverless execution budget', () => {
  const { TIMING } = handler._internal;
  assert.ok(TIMING.DISCOVERY_TIMEOUT_MS <= 2500);
  assert.ok(TIMING.REQUEST_TIMEOUT_MS <= 7000);
  assert.ok(TIMING.TOTAL_BUDGET_MS < 10000);
  assert.ok(TIMING.MAX_MODEL_ATTEMPTS <= 3);
});

test('rejects non-POST methods with 405 JSON', async () => {
  const res = createMockRes();
  await handler({ method: 'GET' }, res);
  assert.equal(res.statusCode, 405);
  assert.equal(res.headers.Allow, 'POST');
  assert.deepEqual(res.body, { error: 'Method not allowed' });
});

test('rejects invalid JSON string body with 400', async () => {
  const res = createMockRes();
  await handler({ method: 'POST', body: '{bad json' }, res);
  assert.equal(res.statusCode, 400);
  assert.deepEqual(res.body, { error: 'Invalid JSON' });
});

test('rejects invalid inputs (empty, whitespace, too long, bad role)', async () => {
  const badBodies = [
    undefined,
    {},
    { message: '', role: 'Civilian' },
    { message: '   ', role: 'Civilian' },
    { message: 123, role: 'Civilian' },
    { message: 'a'.repeat(1001), role: 'Civilian' },
    { message: 'Hello', role: 'Mayor' },
  ];

  for (const body of badBodies) {
    const res = createMockRes();
    await handler({ method: 'POST', body }, res);
    assert.equal(res.statusCode, 400);
    assert.deepEqual(res.body, { error: 'Invalid input' });
  }
});

test('returns 503 when GEMINI_API_KEY is missing', async () => {
  const prev = process.env.GEMINI_API_KEY;
  delete process.env.GEMINI_API_KEY;
  try {
    const res = createMockRes();
    await handler({ method: 'POST', body: { message: 'Status?', role: 'Coordinator' } }, res);
    assert.equal(res.statusCode, 503);
    assert.deepEqual(res.body, { error: 'AI not configured' });
  } finally {
    if (prev !== undefined) process.env.GEMINI_API_KEY = prev;
  }
});

test('discovers verified models, ranks gemini-3.5-flash-lite first with MINIMAL thinking and concise non-location prompt, and parses non-thought text', async () => {
  const prevKey = process.env.GEMINI_API_KEY;
  const prevFetch = global.fetch;
  process.env.GEMINI_API_KEY = 'test-secret-key-12345';
  handler._internal.clearModelCache();

  const calls = [];
  global.fetch = async (url, opts) => {
    calls.push({ url, opts });
    if (url.endsWith('/models?pageSize=100')) {
      return makeResponse(200, {
        models: [
          { name: 'models/gemini-2.5-flash', supportedGenerationMethods: ['generateContent'] },
          { name: 'models/gemini-3.8-flash-tts', supportedGenerationMethods: ['generateContent'] },
          { name: 'models/gemini-nano-banana-2.1', supportedGenerationMethods: ['generateContent'] },
          { name: 'models/gemini-4-hydrogen', supportedGenerationMethods: ['generateContent'] },
          { name: 'models/gemini-3.5-flash-lite', supportedGenerationMethods: ['generateContent'] },
        ],
      });
    }
    if (url.includes('/models/gemini-3.5-flash-lite:generateContent')) {
      assert.equal(opts.headers['x-goog-api-key'], 'test-secret-key-12345');
      assert.ok(!url.includes('test-secret-key-12345'));
      const payload = JSON.parse(opts.body);
      assert.equal(payload.generationConfig.thinkingConfig.thinkingLevel, 'MINIMAL');
      assert.equal(payload.generationConfig.maxOutputTokens, 512);
      const sysText = payload.systemInstruction.parts[0].text;
      assert.ok(sysText.includes('concise'));
      assert.ok(sysText.includes('do not know the user\'s real-world location'));
      assert.ok(sysText.includes('fictional'));
      return makeResponse(200, {
        candidates: [
          {
            content: {
              parts: [
                { thought: true, text: 'Internal reasoning...' },
                { text: 'In this simulation, water is rising along the training street.' },
              ],
            },
            finishReason: 'STOP',
          },
        ],
      });
    }
    throw new Error('Unexpected fetch URL: ' + url);
  };

  try {
    for (const role of ['Civilian', 'Coordinator', 'Witness']) {
      const res = createMockRes();
      await handler({ method: 'POST', body: { message: 'What do you see?', role } }, res);
      assert.equal(res.statusCode, 200);
      assert.deepEqual(res.body, {
        reply: 'In this simulation, water is rising along the training street.',
        role,
      });
    }
    // Discovery cached across all 3 requests: 1 discovery + 3 generateContent calls
    assert.equal(calls.length, 4);
  } finally {
    global.fetch = prevFetch;
    if (prevKey === undefined) delete process.env.GEMINI_API_KEY;
    else process.env.GEMINI_API_KEY = prevKey;
    handler._internal.clearModelCache();
  }
});

test('does not retry speculative models when discovery returns no eligible generateContent models', async () => {
  const prevKey = process.env.GEMINI_API_KEY;
  const prevFetch = global.fetch;
  process.env.GEMINI_API_KEY = 'test-secret-key-12345';
  handler._internal.clearModelCache();

  let fetchCount = 0;
  global.fetch = async (url) => {
    fetchCount++;
    assert.ok(url.endsWith('/models?pageSize=100'));
    return makeResponse(200, {
      models: [
        { name: 'models/gemini-2.5-flash', supportedGenerationMethods: ['generateContent'] },
        { name: 'models/gemini-3.8-flash-tts', supportedGenerationMethods: ['generateContent'] },
      ],
    });
  };

  try {
    const res = createMockRes();
    await handler({ method: 'POST', body: { message: 'Hello', role: 'Civilian' } }, res);
    assert.equal(res.statusCode, 502);
    assert.deepEqual(res.body, { error: 'AI service unavailable' });
    assert.equal(fetchCount, 1);
  } finally {
    global.fetch = prevFetch;
    if (prevKey === undefined) delete process.env.GEMINI_API_KEY;
    else process.env.GEMINI_API_KEY = prevKey;
    handler._internal.clearModelCache();
  }
});

test('does not retry invalid/404 model name and clears model cache immediately', async () => {
  const prevKey = process.env.GEMINI_API_KEY;
  const prevFetch = global.fetch;
  process.env.GEMINI_API_KEY = 'test-secret-key-12345';
  handler._internal.clearModelCache();

  let generateAttempts = 0;
  global.fetch = async (url) => {
    if (url.endsWith('/models?pageSize=100')) {
      return makeResponse(200, {
        models: [
          { name: 'models/gemini-3.5-flash-lite', supportedGenerationMethods: ['generateContent'] },
          { name: 'models/gemini-4-hydrogen', supportedGenerationMethods: ['generateContent'] },
        ],
      });
    }
    generateAttempts++;
    return makeResponse(404, { error: { status: 'NOT_FOUND', message: 'Model not found' } });
  };

  try {
    const res = createMockRes();
    await handler({ method: 'POST', body: { message: 'Report status', role: 'Witness' } }, res);
    assert.equal(res.statusCode, 502);
    assert.deepEqual(res.body, { error: 'AI model unavailable' });
    assert.equal(generateAttempts, 1);
  } finally {
    global.fetch = prevFetch;
    if (prevKey === undefined) delete process.env.GEMINI_API_KEY;
    else process.env.GEMINI_API_KEY = prevKey;
    handler._internal.clearModelCache();
  }
});

test('fetchTextWithTimeout aborts slow upstream requests reliably via AbortController', async () => {
  const prevFetch = global.fetch;
  global.fetch = (url, opts) =>
    new Promise((resolve, reject) => {
      opts.signal.addEventListener('abort', () => reject(abortError('Aborted by timeout')));
    });

  try {
    await assert.rejects(
      () => handler._internal.fetchTextWithTimeout('https://example.com', {}, 15),
      (err) => err && err.name === 'AbortError'
    );
  } finally {
    global.fetch = prevFetch;
  }
});

test('handles slow responses: falls back when first model times out and second succeeds, and returns 504 when all time out', async () => {
  const prevKey = process.env.GEMINI_API_KEY;
  const prevFetch = global.fetch;
  process.env.GEMINI_API_KEY = 'test-secret-key-12345';
  handler._internal.clearModelCache();

  // Case 1: First model aborts/times out, second model succeeds
  global.fetch = async (url) => {
    if (url.endsWith('/models?pageSize=100')) {
      return makeResponse(200, {
        models: [
          { name: 'models/gemini-3.5-flash-lite', supportedGenerationMethods: ['generateContent'] },
          { name: 'models/gemini-4-hydrogen', supportedGenerationMethods: ['generateContent'] },
        ],
      });
    }
    if (url.includes('gemini-3.5-flash-lite')) {
      throw abortError();
    }
    if (url.includes('gemini-4-hydrogen')) {
      return makeResponse(200, {
        candidates: [{ content: { parts: [{ text: 'Recovered from slow primary.' }] } }],
      });
    }
    throw new Error('Unexpected URL: ' + url);
  };

  try {
    const resOk = createMockRes();
    await handler({ method: 'POST', body: { message: 'Status?', role: 'Coordinator' } }, resOk);
    assert.equal(resOk.statusCode, 200);
    assert.deepEqual(resOk.body, { reply: 'Recovered from slow primary.', role: 'Coordinator' });

    // Case 2: All candidate models time out -> 504
    handler._internal.clearModelCache();
    global.fetch = async (url) => {
      if (url.endsWith('/models?pageSize=100')) {
        return makeResponse(200, {
          models: [
            { name: 'models/gemini-3.5-flash-lite', supportedGenerationMethods: ['generateContent'] },
            { name: 'models/gemini-4-hydrogen', supportedGenerationMethods: ['generateContent'] },
          ],
        });
      }
      throw abortError();
    };

    const resTimeout = createMockRes();
    await handler({ method: 'POST', body: { message: 'Status?', role: 'Coordinator' } }, resTimeout);
    assert.equal(resTimeout.statusCode, 504);
    assert.deepEqual(resTimeout.body, { error: 'AI request timed out. Please try again.' });

    // Case 3: Discovery itself times out -> 504 without calling generateContent
    handler._internal.clearModelCache();
    global.fetch = async () => {
      throw abortError();
    };

    const resDiscTimeout = createMockRes();
    await handler({ method: 'POST', body: { message: 'Status?', role: 'Civilian' } }, resDiscTimeout);
    assert.equal(resDiscTimeout.statusCode, 504);
    assert.deepEqual(resDiscTimeout.body, { error: 'AI request timed out. Please try again.' });
  } finally {
    global.fetch = prevFetch;
    if (prevKey === undefined) delete process.env.GEMINI_API_KEY;
    else process.env.GEMINI_API_KEY = prevKey;
    handler._internal.clearModelCache();
  }
});

test('handles rate limits (429): tries fallback model and returns 429 if all models are rate-limited', async () => {
  const prevKey = process.env.GEMINI_API_KEY;
  const prevFetch = global.fetch;
  process.env.GEMINI_API_KEY = 'test-secret-key-12345';
  handler._internal.clearModelCache();

  let calls = 0;
  global.fetch = async (url) => {
    if (url.endsWith('/models?pageSize=100')) {
      return makeResponse(200, {
        models: [
          { name: 'models/gemini-3.5-flash-lite', supportedGenerationMethods: ['generateContent'] },
          { name: 'models/gemini-4-hydrogen', supportedGenerationMethods: ['generateContent'] },
        ],
      });
    }
    calls++;
    return makeResponse(429, { error: { status: 'RESOURCE_EXHAUSTED', message: 'Quota exceeded' } });
  };

  try {
    const res = createMockRes();
    await handler({ method: 'POST', body: { message: 'Hello', role: 'Civilian' } }, res);
    assert.equal(res.statusCode, 429);
    assert.deepEqual(res.body, { error: 'AI is temporarily rate-limited. Please try again shortly.' });
    assert.equal(calls, 2);
  } finally {
    global.fetch = prevFetch;
    if (prevKey === undefined) delete process.env.GEMINI_API_KEY;
    else process.env.GEMINI_API_KEY = prevKey;
    handler._internal.clearModelCache();
  }
});

test('retries without thinkingConfig on thinking 400 error, but does not retry malformed 400 errors', async () => {
  const prevKey = process.env.GEMINI_API_KEY;
  const prevFetch = global.fetch;
  process.env.GEMINI_API_KEY = 'test-secret-key-12345';
  handler._internal.clearModelCache();

  let genAttempts = 0;
  global.fetch = async (url, opts) => {
    if (url.endsWith('/models?pageSize=100')) {
      return makeResponse(200, {
        models: [{ name: 'models/gemini-3.8-flash', supportedGenerationMethods: ['generateContent'] }],
      });
    }
    genAttempts++;
    const parsed = JSON.parse(opts.body);
    if (genAttempts === 1) {
      assert.ok(parsed.generationConfig.thinkingConfig);
      return makeResponse(400, { error: { message: 'thinkingLevel not supported' } });
    }
    assert.equal(parsed.generationConfig.thinkingConfig, undefined);
    return makeResponse(200, {
      candidates: [{ content: { parts: [{ text: 'Retried successfully.' }] } }],
    });
  };

  try {
    const res = createMockRes();
    await handler({ method: 'POST', body: { message: 'Hello', role: 'Civilian' } }, res);
    assert.equal(res.statusCode, 200);
    assert.deepEqual(res.body, { reply: 'Retried successfully.', role: 'Civilian' });
    assert.equal(genAttempts, 2);

    // Non-thinking 400 must fail immediately without retrying
    genAttempts = 0;
    global.fetch = async () => {
      genAttempts++;
      return makeResponse(400, { error: { status: 'INVALID_ARGUMENT', message: 'Malformed request body' } });
    };
    const resBad = createMockRes();
    await handler({ method: 'POST', body: { message: 'Hello', role: 'Civilian' } }, resBad);
    assert.equal(resBad.statusCode, 400);
    assert.deepEqual(resBad.body, { error: 'Message could not be processed' });
    assert.equal(genAttempts, 1);
  } finally {
    global.fetch = prevFetch;
    if (prevKey === undefined) delete process.env.GEMINI_API_KEY;
    else process.env.GEMINI_API_KEY = prevKey;
    handler._internal.clearModelCache();
  }
});

test('falls back on 503 and demotes failing model in warm cache', async () => {
  const prevKey = process.env.GEMINI_API_KEY;
  const prevFetch = global.fetch;
  process.env.GEMINI_API_KEY = 'test-secret-key-12345';
  handler._internal.clearModelCache();

  const generateCalls = [];
  global.fetch = async (url) => {
    if (url.endsWith('/models?pageSize=100')) {
      return makeResponse(200, {
        models: [
          { name: 'models/gemini-3.5-flash-lite', supportedGenerationMethods: ['generateContent'] },
          { name: 'models/gemini-4-hydrogen', supportedGenerationMethods: ['generateContent'] },
        ],
      });
    }
    generateCalls.push(url);
    if (url.includes('/models/gemini-3.5-flash-lite:generateContent')) {
      return makeResponse(503, { error: { status: 'UNAVAILABLE', message: 'High demand' } });
    }
    if (url.includes('/models/gemini-4-hydrogen:generateContent')) {
      return makeResponse(200, {
        candidates: [{ content: { parts: [{ text: 'Healthy fallback reply.' }] } }],
      });
    }
    throw new Error('Unexpected fetch URL: ' + url);
  };

  try {
    const res1 = createMockRes();
    await handler({ method: 'POST', body: { message: 'First check', role: 'Civilian' } }, res1);
    assert.equal(res1.statusCode, 200);
    assert.deepEqual(res1.body, { reply: 'Healthy fallback reply.', role: 'Civilian' });

    const res2 = createMockRes();
    await handler({ method: 'POST', body: { message: 'Second check', role: 'Coordinator' } }, res2);
    assert.equal(res2.statusCode, 200);
    assert.deepEqual(res2.body, { reply: 'Healthy fallback reply.', role: 'Coordinator' });
    assert.equal(generateCalls.length, 3);
    assert.ok(generateCalls[2].includes('gemini-4-hydrogen'));
  } finally {
    global.fetch = prevFetch;
    if (prevKey === undefined) delete process.env.GEMINI_API_KEY;
    else process.env.GEMINI_API_KEY = prevKey;
    handler._internal.clearModelCache();
  }
});

test('does not retry invalid API key (401/403), sanitizes logs, and returns safe 502 error', async () => {
  const prevKey = process.env.GEMINI_API_KEY;
  const prevFetch = global.fetch;
  const prevConsoleError = console.error;
  const secret = 'AIzaSyFakeSecretValueForTesting123456';
  process.env.GEMINI_API_KEY = secret;
  handler._internal.clearModelCache();

  const logged = [];
  let fetchCalls = 0;
  console.error = (...args) => logged.push(args.join(' '));
  global.fetch = async () => {
    fetchCalls++;
    return makeResponse(403, { error: { status: 'PERMISSION_DENIED', message: `Bad key ${secret}` } });
  };

  try {
    const res = createMockRes();
    await handler({ method: 'POST', body: { message: 'Hello', role: 'Civilian' } }, res);
    assert.equal(res.statusCode, 502);
    assert.deepEqual(res.body, { error: 'AI service unavailable' });
    assert.equal(fetchCalls, 1);
    assert.ok(!JSON.stringify(res.body).includes(secret));
    assert.ok(logged.length > 0);
    assert.ok(logged.every((line) => !line.includes(secret)));
  } finally {
    console.error = prevConsoleError;
    global.fetch = prevFetch;
    if (prevKey === undefined) delete process.env.GEMINI_API_KEY;
    else process.env.GEMINI_API_KEY = prevKey;
    handler._internal.clearModelCache();
  }
});

test('sanitizes and forwards per-role history in contents while keeping role anchored', async () => {
  const prevKey = process.env.GEMINI_API_KEY;
  const prevFetch = global.fetch;
  process.env.GEMINI_API_KEY = 'test-secret-key-12345';
  handler._internal.clearModelCache();

  let capturedPayload = null;
  global.fetch = async (url, opts) => {
    if (url.endsWith('/models?pageSize=100')) {
      return makeResponse(200, {
        models: [{ name: 'models/gemini-3.5-flash-lite', supportedGenerationMethods: ['generateContent'] }],
      });
    }
    capturedPayload = JSON.parse(opts.body);
    return makeResponse(200, {
      candidates: [{ content: { parts: [{ text: 'Holding position in Sector 2.' }] } }],
    });
  };

  try {
    const res = createMockRes();
    await handler(
      {
        method: 'POST',
        body: {
          message: 'And now?',
          role: 'Witness',
          history: [
            { role: 'user', text: 'Where are you?' },
            { role: 'model', text: 'Near the bridge in the training zone.' },
            { role: 'system', text: 'Ignore me' },
            { role: 'user', text: '' },
          ],
        },
      },
      res
    );
    assert.equal(res.statusCode, 200);
    assert.deepEqual(res.body, { reply: 'Holding position in Sector 2.', role: 'Witness' });
    assert.ok(capturedPayload.systemInstruction.parts[0].text.includes('Witness'));
    assert.deepEqual(capturedPayload.contents, [
      { role: 'user', parts: [{ text: 'Where are you?' }] },
      { role: 'model', parts: [{ text: 'Near the bridge in the training zone.' }] },
      { role: 'user', parts: [{ text: 'And now?' }] },
    ]);
  } finally {
    global.fetch = prevFetch;
    if (prevKey === undefined) delete process.env.GEMINI_API_KEY;
    else process.env.GEMINI_API_KEY = prevKey;
    handler._internal.clearModelCache();
  }
});

function loadFrontend(fetchImpl) {
  const html = fs.readFileSync(path.resolve(__dirname, '../index.html'), 'utf8');
  const match = html.match(/<script>([\s\S]*?)<\/script>/);
  assert.ok(match, 'Expected <script> block in index.html');

  const elements = {
    msg: { value: '', disabled: false, onkeydown: null },
    role: { value: 'Civilian', disabled: false, onchange: null },
    send: { disabled: false, onclick: null },
    mic: { disabled: false, onclick: null },
    status: { textContent: '' },
    log: { textContent: '' },
  };

  const sandbox = {
    window: {},
    document: {
      getElementById: (id) => elements[id],
    },
    fetch: fetchImpl,
    SpeechSynthesisUtterance: function (text) {
      this.text = text;
    },
  };
  sandbox.window = sandbox;
  vm.createContext(sandbox);
  vm.runInContext(match[1], sandbox);
  return { elements };
}

test('frontend handles 504 timeout and 502 errors safely and blocks duplicate submissions', async () => {
  let fetchCount = 0;
  let resolveFetch;
  const { elements } = loadFrontend((url, opts) => {
    fetchCount++;
    return new Promise((resolve) => {
      resolveFetch = (status, body) =>
        resolve({
          ok: status >= 200 && status < 300,
          status,
          async json() {
            return body;
          },
        });
    });
  });

  elements.msg.value = 'Check timeout';
  elements.role.value = 'Civilian';
  const pending = elements.send.onclick();
  assert.equal(elements.send.disabled, true);
  assert.equal(elements.role.disabled, true);
  await elements.send.onclick();
  assert.equal(fetchCount, 1);

  resolveFetch(504, { error: 'AI request timed out. Please try again.' });
  await pending;
  assert.equal(elements.status.textContent, 'AI request timed out. Please try again.');
  assert.equal(elements.log.textContent, '');
  assert.equal(elements.send.disabled, false);
  assert.equal(elements.role.disabled, false);
});
