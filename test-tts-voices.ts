import { GoogleGenAI } from "@google/genai";
import * as dotenv from "dotenv";
dotenv.config();

const ai = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY });
async function testVoice(voiceName: string) {
  try {
    const res = await ai.models.generateContent({
      model: "gemini-3.1-flash-tts-preview",
      contents: [{ parts: [{ text: "Hello" }] }],
      config: {
        responseModalities: ["AUDIO"],
        speechConfig: { voiceConfig: { prebuiltVoiceConfig: { voiceName } } }
      }
    });
    const audio = res.candidates?.[0]?.content?.parts?.[0]?.inlineData?.data;
    console.log(`${voiceName}: Success! Audio len: ${audio?.length}`);
  } catch(e: any) {
    console.log(`${voiceName}: Failed -`, e.message);
  }
}
async function run() {
  await testVoice("Despina");
  await testVoice("Enceladus");
}
run();
