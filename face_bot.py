import discord
from discord import app_commands
from discord.ext import commands
import aiohttp
import cv2
import os
import numpy as np
from io import BytesIO
from dotenv import load_dotenv
from face_overlay import FaceOverlay  # your class

# Load bot token
load_dotenv()
TOKEN = os.getenv("TOKEN")

# Bot setup
intents = discord.Intents.default()
bot = commands.Bot(command_prefix="!", intents=intents)
face_overlay = FaceOverlay("haarcascade_frontalface_default.xml")

# Sync slash commands on startup
@bot.event
async def on_ready():
    test_guild = discord.Object(id=709540862652186694)
    await bot.tree.sync(guild=test_guild)
    await bot.tree.sync()
    print(f"Logged in as {bot.user}")

# Slash command: /overlay
@bot.tree.command(name="overlay", description="Overlay one image on the faces of another")
@app_commands.describe(
    main="The main image",
    overlay="The overlay image"
)
async def overlay(interaction: discord.Interaction, main: discord.Attachment, overlay: discord.Attachment):
    await interaction.response.defer()  # give bot time to process

    # Download images from Discord
    async with aiohttp.ClientSession() as session:
        async with session.get(main.url) as resp:
            main_bytes = await resp.read()
        async with session.get(overlay.url) as resp:
            overlay_bytes = await resp.read()

    # Convert bytes to OpenCV images
    main_array = np.frombuffer(main_bytes, np.uint8)
    overlay_array = np.frombuffer(overlay_bytes, np.uint8)

    main_image = cv2.imdecode(main_array, cv2.IMREAD_COLOR)
    overlay_image = cv2.imdecode(overlay_array, cv2.IMREAD_UNCHANGED)

    # Save temporary files for FaceOverlay (could be optimized to accept numpy arrays)
    cv2.imwrite("temp_main.png", main_image)
    cv2.imwrite("temp_overlay.png", overlay_image)

    # Apply face overlay
    result_image, faces = face_overlay.apply_overlay(
        base_image_path="temp_main.png",
        overlay_image_path="temp_overlay.png",
        blur_faces=False
    )

    # Check if any faces were detected
    if len(faces) == 0:
        await interaction.followup.send("No faces detected in the main image.", ephemeral=True)
        return

    # Convert result to bytes and send
    _, buffer = cv2.imencode(".png", cv2.cvtColor(result_image, cv2.COLOR_RGB2BGR))
    file = discord.File(BytesIO(buffer.tobytes()), filename="result.png")
    await interaction.followup.send(file=file)

# Run bot
bot.run(TOKEN)
