"""Test the plugin entry point, tool calls, message handling, and image delivery."""

import asyncio
import json
from unittest.mock import AsyncMock, Mock, create_autospec

import httpx
import pytest
import yaml
from astrbot.api import ToolSet
from astrbot.api.message_components import Image
from astrbot.api.provider import ProviderRequest
from data.plugins.astrbot_plugin_seedream import main as plugin_module
from PIL import Image as PillowImage

ARGUMENTS = {"prompt": "cat", "description": "A cat"}
pytestmark = pytest.mark.asyncio


@pytest.mark.parametrize(
    "tool_name", ["seedream_image_generate", "seedream_image_edit"]
)
async def test_tool_executor_to_webp_delivery(
    service, event, png, mock_http, tool_context, finish_turn, tool_name
):
    from astrbot.core.astr_agent_runtime.tool_executor import FunctionToolExecutor
    from astrbot.core.star.context import _resolve_tool_handler_module_path
    from mcp.types import TextContent

    tools = ToolSet(list(service.context.add_llm_tools.call_args.args))
    tool = tools.get_tool(tool_name)
    assert tool is not None
    assert _resolve_tool_handler_module_path(tool) == plugin_module.__name__
    event.get_messages.return_value = [Image.fromBytes(png)]
    event.chain_result.side_effect = lambda parts: (
        plugin_module.AstrMessageEvent.chain_result(event, parts)
    )
    arguments: dict[str, str | list[int]] = {**ARGUMENTS}
    if tool_name == "seedream_image_edit":
        arguments["reference_images"] = [0]
    payloads = []

    def handler(request):
        if request.method == "POST":
            payloads.append(json.loads(request.content))
            return httpx.Response(
                200, json={"data": [{"url": "https://cdn.invalid/image"}]}
            )
        return httpx.Response(200, content=png)

    mock_http(service.api, handler)
    [result] = [
        item
        async for item in FunctionToolExecutor._execute_local(
            tool,
            tool_context,
            tool_call_timeout=None,
            **arguments,
        )
    ]
    assert result is not None
    [content] = result.content
    assert (
        isinstance(content, TextContent) and "Request sent successfully" in content.text
    )
    await finish_turn()
    [payload] = payloads
    if tool_name == "seedream_image_edit":
        assert len(payload["image"]) == 1
        assert payload["image"][0].startswith("data:image/png;base64,")
    else:
        assert "image" not in payload

    sender = service.context.send_message
    sender.assert_awaited_once()
    origin, message = sender.call_args.args
    assert origin == event.unified_msg_origin
    description, image = message.chain
    assert description.text == ARGUMENTS["description"]
    assert image.file == Image.fromFileSystem(str(service.output_dir / "0/0.webp")).file


@pytest.mark.parametrize(
    "tool_name, extra, message",
    [
        ("seedream_image_edit", {}, "requires at least one reference image"),
        (
            "seedream_image_edit",
            {"reference_images": []},
            "requires at least one reference image",
        ),
        (
            "seedream_image_generate",
            {"reference_images": [0]},
            "Use seedream_image_edit",
        ),
    ],
)
async def test_tool_reference_contract_rejects_before_submission(
    service, tool_context, tool_name, extra, message
):
    tools = ToolSet(list(service.context.add_llm_tools.call_args.args))
    tool = tools.get_tool(tool_name)
    assert tool is not None
    service.api.generate = AsyncMock()

    result = await tool.call(tool_context, **ARGUMENTS, **extra)

    assert isinstance(result, str) and message in result
    service.api.generate.assert_not_awaited()
    assert not service.output_dir.exists()


async def test_plugins_coexist_with_independent_tools_and_storage(
    service, tmp_path, monkeypatch
):
    from types import MethodType, SimpleNamespace

    from astrbot.api.star import Context, StarTools

    other_module = pytest.importorskip(
        "data.plugins.astrbot_plugin_openai_image_generation.main"
    )
    context = service.context
    context.provider_manager = SimpleNamespace(llm_tools=ToolSet([]))
    context.add_llm_tools = MethodType(Context.add_llm_tools, context)
    monkeypatch.setattr(StarTools, "get_data_dir", lambda name: tmp_path / name)
    seedream = plugin_module.SeedreamPlugin(context, service.api.config)
    other = other_module.WebpImagePlugin(context, service.api.config)
    try:
        names = [tool.name for tool in context.provider_manager.llm_tools.func_list]
        assert len(names) == len(set(names)) == 5
        assert seedream.service.output_dir != other.service.output_dir
        assert seedream.service.requests_dir != other.service.requests_dir
    finally:
        await seedream.terminate()
        await other.terminate()


async def test_cleanup_protects_pending_delivery(
    service, event, png, monkeypatch, mock_http, finish_turn
):
    entered = asyncio.Event()
    release = asyncio.Event()
    original_send = service.context.send_message

    async def slow_send(origin, message):
        entered.set()
        await release.wait()
        return await original_send(origin, message)

    service.context.send_message = slow_send
    mock_http(
        service.api,
        lambda request: (
            httpx.Response(200, json={"data": [{"url": "https://cdn.invalid/image"}]})
            if request.method == "POST"
            else httpx.Response(200, content=png)
        ),
    )
    await service.generate(event, ARGUMENTS)
    try:
        await service.mark_agent_finished(event)
        await service.release_image_results(event)
        await asyncio.wait_for(entered.wait(), 3)
        size = (service.output_dir / "0/request.yaml").stat().st_size
        monkeypatch.setattr(service.api, "storage_limit", lambda: size + 1)
        assert "No API request was made" in await service.generate(event, ARGUMENTS)
        assert (service.output_dir / "0/0.webp").is_file()
        assert not (service.output_dir / "1/0.webp").exists()
        release.set()
        await finish_turn()
        assert "Request sent successfully" in await service.generate(event, ARGUMENTS)
        await finish_turn()
        assert not (service.output_dir / "0").exists()
        assert (service.output_dir / "2/0.webp").is_file()
    finally:
        release.set()


async def test_generation_rechecks_key_after_help(service, event):
    service.instructions(event)
    service.api.config["api_key"] = ""
    service.api.generate = AsyncMock()

    result = await service.generate(event, ARGUMENTS)
    assert "no usable VOLCENGINE_API_KEY" in result
    service.api.generate.assert_not_awaited()


async def test_combined_delivery_failure_never_regenerates(
    service, event, tmp_path, finish_turn
):
    """Verify failed delivery reports uncertainty without generating or sending again."""
    service.api.generate = AsyncMock(return_value=[tmp_path / "0.webp"])
    service.context.send_message.side_effect = RuntimeError("private upstream response")
    service.logger = Mock()
    result = await service.generate(
        event,
        {"prompt": "Generate a cat", "description": "A cat"},
    )
    assert "Request sent successfully" in result
    await finish_turn()
    service.logger.warning.assert_called_once()
    assert (
        "Background image delivery failed" in service.logger.warning.call_args.args[0]
    )
    assert "private upstream" not in str(service.logger.warning.call_args)
    service.api.generate.assert_awaited_once()
    service.context.send_message.assert_awaited_once()
    service.context.agent.run_turn.assert_awaited_once()
    feedback = service.context.agent.run_turn.call_args.kwargs["input_message"][0].text
    assert "Automatic image delivery: unconfirmed" in feedback
    assert "private upstream" not in feedback


async def test_terminate_cancels_running_and_queued_jobs_before_closing(
    plugin, service, event
):
    """Unloading cancels both active and queued work before closing the HTTP client."""
    entered = asyncio.Event()
    cancelled = asyncio.Event()

    async def slow_generate(*_args, **_kwargs):
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    async def close():
        assert cancelled.is_set()

    service.api.generate = AsyncMock(side_effect=slow_generate)
    service.api.close = AsyncMock(side_effect=close)
    first = asyncio.create_task(service.generate(event, ARGUMENTS))
    await asyncio.wait_for(entered.wait(), timeout=1)
    queued = asyncio.Event()
    run = service._run_generation

    async def run_second(*args):
        queued.set()
        await run(*args)

    service._run_generation = run_second
    second = asyncio.create_task(service.generate(event, ARGUMENTS))
    await asyncio.wait_for(queued.wait(), 1)
    await asyncio.wait_for(plugin.terminate(), timeout=1)
    service.api.generate.assert_awaited_once()
    service.api.close.assert_awaited_once()
    service.context.send_message.assert_not_awaited()
    assert "shutting down" in await service.generate(event, ARGUMENTS)
    results = await asyncio.gather(first, second, return_exceptions=True)
    assert all(isinstance(result, asyncio.CancelledError) for result in results)


async def test_invalid_arguments_do_not_create_a_quota_receipt(service, event):
    result = await service.generate(event, {"prompt": "", "description": "A cat"})
    assert "Invalid image arguments" in result
    assert not service.requests_dir.exists()


async def test_archive_failure_does_not_enqueue(service, event, monkeypatch):
    """The tool must not acknowledge a queued job when its request cannot be saved."""
    monkeypatch.setattr(
        service.api, "create_request", Mock(side_effect=OSError("private path"))
    )
    service.api.generate = AsyncMock()
    result = await service.generate(event, ARGUMENTS)
    assert "No image task was queued" in result
    assert "private path" not in result
    service.api.generate.assert_not_awaited()


async def test_quota_handles_sender_ids_containing_path_separators(
    service, event, finish_turn
):
    service.api.config["per_user_max_images"] = 1
    user_id = "../../someone/用户"
    event.get_sender_id.return_value = user_id
    service.api.generate = AsyncMock(return_value=[])
    assert "Request sent successfully" in await service.generate(event, ARGUMENTS)
    await finish_turn()

    archive = yaml.safe_load((service.output_dir / "0/request.yaml").read_text())
    assert archive["user_id"] == user_id
    assert len(list(service.requests_dir.glob("*.log"))) == 2
    assert "limit exceeded" in await service.generate(event, ARGUMENTS)


@pytest.mark.parametrize("platform", ["webchat", "qq_official"])
async def test_ready_results_wait_for_final_reply(plugin, service, event, platform):
    event.get_platform_name.return_value = platform
    service.api.generate = AsyncMock(return_value=[])
    ready = asyncio.Event()
    generate = service._generate

    async def prepare(*args):
        result = await generate(*args)
        ready.set()
        return result

    service._generate = prepare
    sender = event.send if platform == "qq_official" else service.context.send_message
    await service.generate(event, ARGUMENTS)
    await asyncio.wait_for(ready.wait(), 1)

    await plugin.release_image_results(event)
    await asyncio.sleep(0)
    sender.assert_not_awaited()
    await plugin.mark_agent_finished(event, Mock(), Mock())
    await asyncio.sleep(0)
    sender.assert_not_awaited()

    other = create_autospec(plugin_module.AstrMessageEvent, instance=True)
    other.unified_msg_origin = event.unified_msg_origin
    await plugin.mark_agent_finished(other, Mock(), Mock())
    await plugin.release_image_results(other)
    await asyncio.sleep(0)
    sender.assert_not_awaited()

    await plugin.release_image_results(event)
    await asyncio.wait_for(asyncio.gather(*service._tasks), 1)
    sender.assert_awaited_once()


@pytest.mark.parametrize("cancelled", [False, True])
async def test_pipeline_completion_releases_without_final_message(
    plugin, service, event, cancelled
):
    """Empty or interrupted turns can finish without a message-sent hook."""
    queued = asyncio.Event()
    finish = asyncio.Event()
    service.api.generate = AsyncMock(return_value=[])

    async def pipeline():
        await plugin.track_turn_completion(event, ProviderRequest())
        assert "Request sent successfully" in await service.generate(
            event,
            ARGUMENTS,
        )
        queued.set()
        await finish.wait()

    owner = asyncio.create_task(pipeline())
    await asyncio.wait_for(queued.wait(), 1)
    service.context.send_message.assert_not_awaited()
    if cancelled:
        owner.cancel()
    else:
        finish.set()
    await asyncio.gather(owner, return_exceptions=True)
    await asyncio.wait_for(asyncio.gather(*service._tasks), 1)
    service.context.send_message.assert_awaited_once()


async def test_unload_cancels_result_waiting_for_reply(plugin, service, event):
    service.api.generate = AsyncMock(return_value=[])
    assert "Request sent successfully" in await service.generate(
        event,
        ARGUMENTS,
    )
    await asyncio.sleep(0)
    await asyncio.wait_for(plugin.terminate(), 1)
    service.context.send_message.assert_not_awaited()


async def test_multiple_images_in_one_turn_use_distinct_archives(
    service, event, image_bytes, mock_http, finish_turn
):
    """Deliver each queued image from its own archive after the agent finishes."""
    colors = [(255, 0, 0), (0, 0, 255)]
    sources = [image_bytes("PNG", color=color) for color in colors]
    submitted = []

    def respond(request):
        if request.method == "POST":
            index = len(submitted)
            submitted.append(request)
            return httpx.Response(
                200, json={"data": [{"url": f"https://cdn.invalid/{index}"}]}
            )
        return httpx.Response(200, content=sources[int(request.url.path[1:])])

    mock_http(service.api, respond)
    for index in range(len(sources)):
        result = await asyncio.wait_for(
            service.generate(event, {**ARGUMENTS, "description": f"Image {index}"}), 5
        )
        assert "Request sent successfully" in result
    service.context.send_message.assert_not_awaited()
    await finish_turn()
    assert len(submitted) == len(sources)
    deliveries = service.context.send_message.call_args_list
    assert len(deliveries) == len(sources)
    delivered = {(call.args[1][0].text, call.args[1][1].file) for call in deliveries}
    for index, color in enumerate(colors):
        path = service.output_dir / f"{index}/0.webp"
        with PillowImage.open(path) as result:
            assert result.getpixel((0, 0)) == color
        assert (f"Image {index}", Image.fromFileSystem(str(path)).file) in delivered
