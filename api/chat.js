
module.exports = async function (req, res) {
  if (req.method !== 'POST') {
    return res.status(405).json({ error: 'Method not allowed' });
  }

  const { message, role } = req.body || {};

  if (
    typeof message !== 'string' ||
    !message.trim() ||
    message.length > 1000 ||
    !['Civilian', 'Coordinator', 'Witness'].includes(role)
  ) {
    return res.status(400).json({ error: 'Invalid input' });
  }

  const apiKey = process.env.GEMINI_API_KEY;

  if (!apiKey) {
    console.error('[ECHO] GEMINI_API_KEY is missing.');
    return res.status(503).json({ error: 'AI not configured' });
  }

  try {
    const model = 'gemini-3.5-flash';

    const upstream = await fetch(
      `https://generativelanguage.googleapis.com/v1beta/models/${model}:generateContent`,
      {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'x-goog-api-key': apiKey,
        },
        body: JSON.stringify({
          systemInstruction: {
            parts: [
              {
                text:
                  'You are the ' +
                  role +
                  ' in a fictional flood preparedness training exercise. ' +
                  'Stay in character, respond naturally and concisely, ' +
                  'and do not present the simulation as real emergency advice.',
              },
            ],
          },
          contents: [
            {
              role: 'user',
              parts: [{ text: message.trim() }],
            },
          ],
          generationConfig: {
            maxOutputTokens: 300,
            temperature: 0.7,
          },
        }),
      }
    );

    const responseText = await upstream.text();

    let data;
    try {
      data = JSON.parse(responseText);
    } catch {
      console.error('[ECHO] Invalid JSON from Gemini.');
      return res.status(502).json({ error: 'AI unavailable' });
    }

    if (!upstream.ok) {
      console.error(
        '[ECHO] Gemini HTTP ' +
          upstream.status +
          ': ' +
          JSON.stringify(data.error || {}).slice(0, 1000)
      );

      return res.status(502).json({
        error: 'AI unavailable',
        providerStatus: upstream.status,
      });
    }

    const reply = data.candidates?.[0]?.content?.parts
      ?.filter((part) => !part.thought && typeof part.text === 'string')
      .map((part) => part.text)
      .join(' ')
      .trim();

    if (!reply) {
      console.error(
        '[ECHO] No usable reply. Finish reason:',
        data.candidates?.[0]?.finishReason || 'unknown'
      );

      return res.status(502).json({ error: 'AI returned no response' });
    }

    return res.status(200).json({ reply });
  } catch (error) {
    console.error(
      '[ECHO] Request failed:',
      error?.message || 'Unknown server error'
    );

    return res.status(502).json({ error: 'AI unavailable' });
  }
};
