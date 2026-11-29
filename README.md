# Sahayak

Sahayak is a Hindi, Hinglish, and English voice-first prototype for everyday phone tasks. The core flow creates, updates, and reopens a saved shopping list by voice. WhatsApp actions run inside a practice phone.

[Open the live demo](https://pari0107.github.io/sahayak/)

## Run with Docker Compose

From the repository root, run:

```sh
docker compose up --build
```

Open [localhost:3000](http://localhost:3000/) and allow microphone access in a browser that supports Web Speech Recognition, such as Chrome. You can also type commands. The container serves static files and starts without secret keys. The first MiniLM download and browser speech recognition may require internet access. Lists and conversations are stored in the browser.

## Try the core flow

1. Say “Mujhe kirane ki list banani hai.”
2. Name it “Kal ka samaan.”
3. Say “Doodh, anda aur bread.”
4. Say “Bread hata do, uski jagah poha add karo.”
5. Say “Save karo,” then “Kal ka samaan list kholo.”

## Compare understanding models

The normal demo uses MiniLM. Open the [E5 Small trial](https://pari0107.github.io/sahayak/?model=e5) to try the same flows with multilingual E5 Small. Both links use the same saved lists in the same browser. E5 Small downloads about 118 MB of quantized weights on first use.
