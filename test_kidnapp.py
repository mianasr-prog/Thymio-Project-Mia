from tdmclient import ClientAsync
import asyncio

async def main():
    client = ClientAsync()
    node = await client.wait_for_node()
    await node.lock()

    print("Monitoring ground sensors...")
    while True:
        # Lire les 2 capteurs de sol (ground.delta)
        await node.wait_for_variables({"prox.ground.reflected"})
        ground = node.v.prox.ground.reflected[:2]  # liste: [gauche, droite]

        left, right = ground

        if left > 10 or right > 10:
            # Couleur BLEU si le sol est détecté
            await node.set_variables({"leds.top": [0, 0, 255]})
        else:
            # LEDs OFF sinon
            await node.set_variables({"leds.top": [255, 0, 0]})

        await asyncio.sleep(0.1)

    await node.unlock()

asyncio.run(main())

