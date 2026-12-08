import { createServer } from 'node:http';
import { build } from './build.mjs';

export async function serve(html, onPixels = null, port = 0) {
  const server = createServer(async (request,response) => {
    if (request.method === 'GET' && request.url === '/favicon.ico') {
      response.writeHead(204).end();
      return;
    }
    if (request.method === 'GET' && request.url.split('?')[0] === '/') {
      response.writeHead(200,{ 'content-type':'text/html; charset=utf-8','cache-control':'no-store' });
      response.end(html);
      return;
    }
    if (onPixels && request.method === 'POST' && request.url === '/frame') {
      try {
        const chunks = [];
        for await (const data of request) chunks.push(data);
        await onPixels(Buffer.concat(chunks),request.headers['x-frame-count']);
        response.writeHead(204).end();
      } catch (error) {
        response.writeHead(500).end(String(error));
      }
      return;
    }
    response.writeHead(404).end();
  });
  await new Promise((resolve,reject) => {
    server.once('error',reject);
    server.listen(port,'127.0.0.1',resolve);
  });
  return { url: `http://127.0.0.1:${server.address().port}/`, close: () => server.close() };
}

if (process.argv[1]?.endsWith('serve.mjs')) {
  const local = await serve(await build(),null,Number(process.argv[2] || 4173));
  console.log(local.url);
}
