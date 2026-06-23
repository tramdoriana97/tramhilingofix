import { GoogleGenAI } from "@google/genai";
import * as dotenv from "dotenv";
import * as fs from "fs";
dotenv.config();

const ai = new GoogleGenAI({
  apiKey: process.env.GEMINI_API_KEY,
});

async function run() {
  try {
    const response = await ai.models.generateContent({
      model: "gemini-3.1-flash-tts-preview",
      contents: [{ parts: [{ text: "Hello natural voice" }] }],
      config: {
        responseModalities: ["AUDIO"],
        speechConfig: {
          voiceConfig: { prebuiltVoiceConfig: { voiceName: "Aoede" } }
        }
      }
    });
    const base64 = response.candidates?.[0]?.content?.parts?.[0]?.inlineData?.data;
    const mime = response.candidates?.[0]?.content?.parts?.[0]?.inlineData?.mimeType;
    console.log("MimeType:", mime);
    if (base64) {
      fs.writeFileSync("test.wav", Buffer.from(base64, 'base64'));
    }
  } catch (e: any) {
    console.error("Error:", e.message);
  }
}
run();
