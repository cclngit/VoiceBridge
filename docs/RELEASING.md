# Publier une version de VoiceBridge

Les releases sont automatiques : le workflow [`.github/workflows/ci.yml`](../.github/workflows/ci.yml)
incrémente la version avec [`scripts/bump_version.py`](../scripts/bump_version.py), crée le tag
`vX.Y.Z`, compile les installeurs et publie la release GitHub avec `SHA256SUMS.txt` et sa
signature `SHA256SUMS.txt.sig`.

| Dans le dernier message de commit | Effet                     |
| --------------------------------- | ------------------------- |
| *(rien)*                          | patch : 0.3.1 → 0.3.2     |
| `[minor]`                         | mineure : 0.3.1 → 0.4.0   |
| `[major]`                         | majeure : 0.3.1 → 1.0.0   |
| `[skip release]`                  | aucune release            |

## Notes de release

Le texte de chaque release vient de [`packaging/RELEASE_NOTES.md`](../packaging/RELEASE_NOTES.md),
suivi de la liste des changements générée par GitHub. Il est réutilisé à chaque version : il doit
rester **court, en anglais** et ne pas décrire une version précise.

## À savoir

- **Chaque push sur `main` publie une vraie release**, y compris le premier push des changements
  qui ont introduit ce mécanisme. Le numéro augmente une fois par push, pas une fois par commit.
- **La CI ajoute un commit sur `main` après chaque push** (`chore(release): vX.Y.Z [skip ci]`).
  Faites `git pull --rebase` avant de travailler à nouveau, sinon votre prochain push sera refusé.
- **Si `main` est protégée** et interdit les pushs directs, l'étape `version` échouera : il faut
  autoriser GitHub Actions à pousser sur la branche (règle de protection → bypass pour
  `github-actions[bot]`).
- **Si une plateforme échoue à la compilation**, le tag est créé mais aucune release n'est
  publiée. Le push suivant crée simplement la version d'après.
- **Les personnes déjà en v0.3.0 n'ont pas le bouton de mise à jour** : elles doivent installer
  la v0.3.1 à la main une fois. Ensuite, l'application propose elle-même les mises à jour.

## Signature des mises à jour

L'application n'installe une mise à jour que si `SHA256SUMS.txt` est signé (Ed25519) par la clé
de release. La moitié publique est dans [`packaging/update_signing_key.pub`](../packaging/update_signing_key.pub)
et compilée dans l'application ; la moitié privée est le secret GitHub `UPDATE_SIGNING_KEY`
(fichier PEM complet, `-----BEGIN PRIVATE KEY-----` compris).

- **Sans ce secret, la release s'arrête** avant publication : rien de non signé n'est publié.
  La CI vérifie aussi que le secret correspond bien à la clé publique du dépôt.
- **Gardez une copie de la clé privée** hors de GitHub (gestionnaire de mots de passe) : un
  secret GitHub ne peut pas être relu.
- **Ne changez pas de clé à la légère** : les versions déjà installées refuseraient toute mise
  à jour signée par une autre clé, et leurs utilisateurs devraient réinstaller à la main. Pour
  changer de clé, publiez d'abord une version qui accepte les deux.
- Les versions jusqu'à v0.3.5 ne vérifient que les empreintes ; la vérification de signature
  commence avec la version qui contient ce changement.

Créer une nouvelle paire de clés (seulement si la précédente est perdue) :

```bash
openssl genpkey -algorithm ed25519 -out update_signing_key.pem
openssl pkey -in update_signing_key.pem -pubout -outform DER | tail -c 32 | od -An -tx1 | tr -d ' \n' > packaging/update_signing_key.pub
gh secret set UPDATE_SIGNING_KEY < update_signing_key.pem
```

La signature Windows (Authenticode, évite l'avertissement SmartScreen) et la notarisation
Apple demandent un certificat payant au nom de l'éditeur : elles ne sont pas en place.

## Sécurité de la CI

- Le jeton GitHub est en lecture seule par défaut ; seules les étapes `version` (commit et tag)
  et `release` (publication) ont le droit d'écrire.
- Chaque action tierce est épinglée sur un commit précis (`@<sha> # v4`). Pour la mettre à jour,
  remplacez le SHA par celui du nouveau tag (`gh api repos/<owner>/<action>/commits/<tag> -q .sha`).

## Vérifier une modification de la CI sans publier

Ouvrez une pull request : la CI compile et teste toutes les plateformes, mais l'étape `version`
et la release ne s'exécutent que sur `main`.
