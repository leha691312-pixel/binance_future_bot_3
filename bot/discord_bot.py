"""
Discord control panel – buttons for status, risk, blacklist, restart, pull&restart.
"""
from __future__ import annotations

import asyncio
import logging
import os
import subprocess
import sys
from typing import TYPE_CHECKING, Optional

import discord
from discord import app_commands
from discord.ui import Button, View, Modal, TextInput

if TYPE_CHECKING:
    from bot.main_loop import TradingBot

logger = logging.getLogger(__name__)


class StatusView(View):
    def __init__(self, bot: "TradingBot"):
        super().__init__(timeout=None)
        self.bot = bot

    @discord.ui.button(label="📊 Status", style=discord.ButtonStyle.primary, custom_id="status")
    async def status_btn(self, interaction: discord.Interaction, button: Button):
        st = self.bot.risk.status_dict()
        embed = discord.Embed(title="Bot Status", color=0x00ff99)
        embed.add_field(name="Mode", value=self.bot.mode, inline=True)
        embed.add_field(name="Equity", value=f"{st['equity']:.2f}", inline=True)
        embed.add_field(name="Daily PnL", value=f"{st['daily_pnl']:.2f}", inline=True)
        embed.add_field(name="Open", value=f"{st['open_positions']}/{st['max_positions']}", inline=True)
        embed.add_field(name="Kill", value=str(st['is_killed']), inline=True)
        embed.add_field(name="Symbols", value=", ".join(st["open_symbols"]) or "—", inline=False)
        await interaction.response.send_message(embed=embed, ephemeral=True)

    @discord.ui.button(label="🛑 Kill Switch", style=discord.ButtonStyle.danger, custom_id="kill")
    async def kill_btn(self, interaction: discord.Interaction, button: Button):
        self.bot.risk.set_kill_switch(True)
        await interaction.response.send_message("Kill switch **ON** – no new trades.", ephemeral=True)

    @discord.ui.button(label="✅ Resume", style=discord.ButtonStyle.success, custom_id="resume")
    async def resume_btn(self, interaction: discord.Interaction, button: Button):
        self.bot.risk.set_kill_switch(False)
        await interaction.response.send_message("Kill switch **OFF** – trading resumed.", ephemeral=True)

    @discord.ui.button(label="blacklist", style=discord.ButtonStyle.secondary, custom_id="bl_list")
    async def bl_list(self, interaction: discord.Interaction, button: Button):
        bl = self.bot.scanner.get_blacklist()
        await interaction.response.send_message(
            f"Blacklist ({len(bl)}):\n" + ("\n".join(bl) if bl else "(empty)"),
            ephemeral=True,
        )

    @discord.ui.button(label="➕ Add BL", style=discord.ButtonStyle.secondary, custom_id="bl_add")
    async def bl_add(self, interaction: discord.Interaction, button: Button):
        await interaction.response.send_modal(BlacklistModal(self.bot, add=True))

    @discord.ui.button(label="➖ Remove BL", style=discord.ButtonStyle.secondary, custom_id="bl_rm")
    async def bl_rm(self, interaction: discord.Interaction, button: Button):
        await interaction.response.send_modal(BlacklistModal(self.bot, add=False))

    @discord.ui.button(label="⚙️ Params", style=discord.ButtonStyle.secondary, custom_id="params")
    async def params_btn(self, interaction: discord.Interaction, button: Button):
        await interaction.response.send_modal(ParamsModal(self.bot))

    @discord.ui.button(label="🔄 Restart", style=discord.ButtonStyle.danger, custom_id="restart")
    async def restart_btn(self, interaction: discord.Interaction, button: Button):
        await interaction.response.send_message("Restarting bot process…", ephemeral=True)
        await self.bot.request_restart()

    @discord.ui.button(label="⬇️ Pull & Restart", style=discord.ButtonStyle.danger, custom_id="pull_restart")
    async def pull_restart(self, interaction: discord.Interaction, button: Button):
        await interaction.response.send_message("git pull + restart…", ephemeral=True)
        try:
            subprocess.run(["git", "pull"], cwd=os.getcwd(), check=False, timeout=60)
        except Exception as e:
            logger.warning("git pull: %s", e)
        await self.bot.request_restart()


class BlacklistModal(Modal, title="Blacklist"):
    symbol = TextInput(label="Symbol", placeholder="BTC/USDT:USDT", required=True)

    def __init__(self, bot: "TradingBot", add: bool = True):
        super().__init__()
        self.bot = bot
        self.add = add

    async def on_submit(self, interaction: discord.Interaction):
        sym = str(self.symbol.value).strip()
        if self.add:
            self.bot.scanner.add_blacklist(sym)
            await interaction.response.send_message(f"Added to blacklist: `{sym}`", ephemeral=True)
        else:
            self.bot.scanner.remove_blacklist(sym)
            await interaction.response.send_message(f"Removed from blacklist: `{sym}`", ephemeral=True)


class ParamsModal(Modal, title="Edit Parameters"):
    top_n = TextInput(label="Top N", placeholder="20", required=False)
    max_pos = TextInput(label="Max Positions", placeholder="5", required=False)
    risk_pct = TextInput(label="Risk % per trade", placeholder="1.0", required=False)
    style = TextInput(label="Style (scalp/day/swing)", placeholder="day", required=False)

    def __init__(self, bot: "TradingBot"):
        super().__init__()
        self.bot = bot

    async def on_submit(self, interaction: discord.Interaction):
        msgs = []
        if self.top_n.value:
            self.bot.scanner.top_n = int(self.top_n.value)
            msgs.append(f"top_n={self.bot.scanner.top_n}")
        if self.max_pos.value:
            self.bot.risk.max_positions = int(self.max_pos.value)
            msgs.append(f"max_pos={self.bot.risk.max_positions}")
        if self.risk_pct.value:
            self.bot.risk.max_risk_per_trade_pct = float(self.risk_pct.value)
            msgs.append(f"risk%={self.bot.risk.max_risk_per_trade_pct}")
        if self.style.value:
            s = self.style.value.strip().lower()
            if s in ("scalp", "day", "swing"):
                self.bot.risk.default_style = s
                msgs.append(f"style={s}")
        await interaction.response.send_message(
            "Updated: " + (", ".join(msgs) if msgs else "nothing"),
            ephemeral=True,
        )


class DiscordController:
    def __init__(self, trading_bot: "TradingBot", token: str, channel_id: str, admin_ids: list):
        self.trading_bot = trading_bot
        self.token = token
        self.channel_id = int(channel_id) if channel_id else 0
        self.admin_ids = set(int(x) for x in admin_ids if x)
        intents = discord.Intents.default()
        intents.message_content = True
        self.client = discord.Client(intents=intents)
        self.tree = app_commands.CommandTree(self.client)

        @self.client.event
        async def on_ready():
            logger.info("Discord connected as %s", self.client.user)
            try:
                await self.tree.sync()
            except Exception as e:
                logger.warning("slash sync: %s", e)
            if self.channel_id:
                ch = self.client.get_channel(self.channel_id)
                if ch:
                    view = StatusView(self.trading_bot)
                    await ch.send("**Binance Futures Bot Control Panel**", view=view)

        @self.tree.command(name="panel", description="Show control panel")
        async def panel_cmd(interaction: discord.Interaction):
            if self.admin_ids and interaction.user.id not in self.admin_ids:
                await interaction.response.send_message("Unauthorized", ephemeral=True)
                return
            await interaction.response.send_message(
                "Control Panel", view=StatusView(self.trading_bot), ephemeral=True
            )

    async def start(self):
        if not self.token:
            logger.warning("Discord token empty – skip Discord")
            return
        await self.client.start(self.token)

    def run_in_thread(self):
        import threading
        def _run():
            asyncio.run(self.start())
        t = threading.Thread(target=_run, daemon=True)
        t.start()
        return t
