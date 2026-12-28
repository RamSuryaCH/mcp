# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Misspelled tool argument names must be rejected, not silently ignored.

The MCP Python SDK drops argument keys the tool does not declare, so an agent
that sends ``maxLength`` instead of ``max_length`` got a full page back with no
signal to correct the call (awslabs/mcp#5364). These tests go through
``call_tool`` — the dispatch path a real ``tools/call`` request takes — rather
than calling the tool functions directly, because the unknown key only exists
in the raw arguments dict.
"""

import pytest
from awslabs.aws_documentation_mcp_server import server_aws, server_aws_cn
from awslabs.aws_documentation_mcp_server.util import DocumentationToolError
from unittest.mock import AsyncMock, MagicMock, patch


DOC_URL = 'https://docs.aws.amazon.com/lambda/latest/dg/welcome.html'
CN_DOC_URL = 'https://docs.amazonaws.cn/en_us/lambda/latest/dg/welcome.html'


class TestUnknownArgumentsRejected:
    """Each tool rejects a near-miss argument name and names the valid ones."""

    @pytest.mark.asyncio
    async def test_read_documentation_rejects_max_length_camel_case(self):
        """The exact repro from #5364: maxLength instead of max_length."""
        with pytest.raises(DocumentationToolError) as excinfo:
            await server_aws.mcp.call_tool(
                'read_documentation', {'url': DOC_URL, 'maxLength': 300}
            )
        message = str(excinfo.value)
        assert 'Unknown argument "maxLength"' in message
        assert 'Valid arguments: url, max_length, start_index' in message

    @pytest.mark.asyncio
    async def test_search_documentation_rejects_limits(self):
        """Limits instead of limit must not silently use the default."""
        with pytest.raises(DocumentationToolError) as excinfo:
            await server_aws.mcp.call_tool(
                'search_documentation',
                {'search_phrase': 'lambda function url cors', 'limits': 2},
            )
        message = str(excinfo.value)
        assert 'Unknown argument "limits"' in message
        assert 'search_phrase' in message
        assert 'limit' in message

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        'tool,arguments,unknown',
        [
            (
                'read_sections',
                {'url': DOC_URL, 'sectionTitles': ['Overview']},
                'sectionTitles',
            ),
            (
                'search_table',
                {'url': DOC_URL, 'query': 'quota', 'maxRows': 5},
                'maxRows',
            ),
            ('recommend', {'url': DOC_URL, 'limit': 3}, 'limit'),
        ],
    )
    async def test_other_tools_reject_unknown_arguments(self, tool, arguments, unknown):
        """Every remaining aws tool rejects an undeclared argument name."""
        with pytest.raises(DocumentationToolError) as excinfo:
            await server_aws.mcp.call_tool(tool, arguments)
        assert f'Unknown argument "{unknown}"' in str(excinfo.value)
        assert 'Valid arguments:' in str(excinfo.value)

    @pytest.mark.asyncio
    async def test_multiple_unknown_arguments_are_all_named(self):
        """All unknown keys are reported in one error, not one round-trip each."""
        with pytest.raises(DocumentationToolError) as excinfo:
            await server_aws.mcp.call_tool(
                'read_documentation',
                {'url': DOC_URL, 'maxLength': 300, 'startIndex': 10},
            )
        message = str(excinfo.value)
        assert '"maxLength"' in message
        assert '"startIndex"' in message

    @pytest.mark.asyncio
    async def test_cn_read_documentation_rejects_max_length_camel_case(self):
        """The aws-cn partition server gets the same protection."""
        with pytest.raises(DocumentationToolError) as excinfo:
            await server_aws_cn.mcp.call_tool(
                'read_documentation', {'url': CN_DOC_URL, 'maxLength': 300}
            )
        assert 'Unknown argument "maxLength"' in str(excinfo.value)

    @pytest.mark.asyncio
    async def test_cn_tool_with_no_arguments_rejects_any_argument(self):
        """A tool that takes no arguments rejects every key sent to it."""
        with pytest.raises(DocumentationToolError) as excinfo:
            await server_aws_cn.mcp.call_tool('get_available_services', {'limit': 5})
        message = str(excinfo.value)
        assert 'Unknown argument "limit"' in message
        assert 'Valid arguments: none' in message


class TestValidArgumentsUnchanged:
    """Calls with only declared arguments behave exactly as before."""

    @pytest.mark.asyncio
    async def test_read_documentation_valid_arguments(self):
        """Declared arguments dispatch to the tool implementation."""
        with patch.object(
            server_aws, 'read_documentation_impl', new=AsyncMock(return_value='page')
        ) as impl:
            result = await server_aws.mcp.call_tool(
                'read_documentation',
                {'url': DOC_URL, 'max_length': 300, 'start_index': 0},
            )
        assert impl.await_count == 1
        assert 'page' in str(result)

    @pytest.mark.asyncio
    async def test_search_documentation_valid_arguments(self):
        """A declared limit is honoured, with the search backend mocked out."""
        response = MagicMock()
        response.status_code = 200
        response.json.return_value = {'suggestions': [], 'queryId': 'q1'}
        client = MagicMock()
        client.__aenter__ = AsyncMock(return_value=client)
        client.__aexit__ = AsyncMock(return_value=None)
        client.post = AsyncMock(return_value=response)
        with patch.object(server_aws.httpx, 'AsyncClient', return_value=client):
            result = await server_aws.mcp.call_tool(
                'search_documentation',
                {'search_phrase': 'lambda', 'limit': 2},
            )
        assert client.post.await_count == 1
        assert 'q1' in str(result)

    @pytest.mark.asyncio
    async def test_cn_read_documentation_valid_arguments(self):
        """Declared arguments dispatch on the aws-cn server too."""
        with patch.object(
            server_aws_cn, 'read_documentation_impl', new=AsyncMock(return_value='page')
        ) as impl:
            result = await server_aws_cn.mcp.call_tool(
                'read_documentation', {'url': CN_DOC_URL, 'max_length': 300}
            )
        assert impl.await_count == 1
        assert 'page' in str(result)
