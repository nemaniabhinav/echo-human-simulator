module.exports = async function (req, res) {
  if (req.method !== 'POST') return res.status(405).end();

  const { message, role } = req.body || {};
  if (
    typeof message !== 'string' ||
    message.length > 1000 ||
    !['Civilian', 'Coordinator', 'Witness'].includes(role)
  ) {
    return res.status(400).json({ error: 'Invalid input' });
  }

  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey) {
    console.error('[ECHO] GEMINI_API_KEY is not configured in this deployment.');
    return res.status(503).json({ error: 'AI not configured' });
  }

  try {
    const upstream = await fetch(
      'https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent',
      {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'x-goog-api-key': apiKey,
        },
        body: JSON.stringify({
          systemInstruction: {
            parts: [{
              text: 'You are the ' + role + ' in a fictional flood preparedness training exercise. Stay in character, give concise responses, do not present this as real emergency advice.',
            }],
          },
          contents: [{ parts: [{ text: message }] }],
          generationConfig: { maxOutputTokens: 300 },
        }),
      }
    );

    if (!upstream.ok) {
      const errorBody = (await upstream.text()).slice(0, 1500);
      console.error('[ECHO] Gemini API returned HTTP ' + upstream.status + ': ' + errorBody);
      return res.status(502).json({
        error: 'AI unavailable',
        providerStatus: upstream.status,
      });
    }

    const data = await upstream.json();
    const reply = data.candidates?.[0]?.content?.parts
      ?.filter((part) => !part.thought)
      .map((part) => part.text)
      .filter(Boolean)
      .join(' ');

    if (!reply) {
      console.error('[ECHO] Gemini returned no usable text. Finish reason:', data.candidates?.[0]?.finishReason || 'unknown');
      return res.status(502).json({ error: 'AI returned no response' });
    }

    return res.status(200).json({ reply });
  } catch (error) {
    console.error('[ECHO] Gemini request failed:', error?.message || 'Unknown server error');
    return res.status(502).json({ error: 'AI unavailable' });
  }
};
