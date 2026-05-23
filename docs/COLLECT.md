# How to Give CASCADE the Data It Needs

> Doc version: 1.1.0 | Last updated: 2026-05-11

---

## Is CASCADE the right tool for this case?

Before you start collecting anything, it helps to know when CASCADE is actually useful.

CASCADE looks at **how a post spread on Reddit**. It looks at things like: how old was the account that posted it, did the content get shared to other subreddits quickly, did the first few people to comment on it already know each other, and so on. These patterns tend to look different when content is fake versus when it is real.

CASCADE is most useful when:

- You have a Reddit post that you think might contain a deepfake or manipulated image
- The post has some engagement (comments, shares, reactions)
- You want a documented, repeatable, evidence-backed analysis rather than just a gut feeling

CASCADE is less useful when:

- The post has zero engagement (only one view, no comments, no shares)
- The content was not posted on Reddit at all
- You want to analyse the image itself pixel by pixel (CASCADE does not do that, it looks at behaviour around the post, not the image contents)

If your case fits, keep reading. If you are dealing with a single isolated image with no posting history, CASCADE can still run but will not have much signal to work with.

---

## What CASCADE needs from you

Every case needs two things inside a folder:

**1. The media file** (`input/media.png`)
This is the image you are investigating. Rename it to `media.png`.

**2. The propagation file** (`input/propagation.json`)
This is structured data about the Reddit post. It describes who posted it, when, how people responded, whether it was shared anywhere else, and so on.

You have two ways to get the propagation file. Option A is automatic and takes about 90 seconds. Option B is manual and gives you more control.

---

## Option A: Let CASCADE collect it for you (recommended)

If you have the Reddit URL and the media file, this is all you need to type:

```
cascade collect --url "https://www.reddit.com/r/worldnews/comments/abc123/post_title/" --media ./your-image.png --case MY-CASE-001
```

Then to run the analysis:

```
cascade analyse --case MY-CASE-001 --seed 42
cascade verify  --case MY-CASE-001
```

That is it. CASCADE will contact Reddit's public data feed, gather everything it needs, and write the propagation file for you. No account or login required.

It makes about 7 or 8 requests and waits 7 seconds between each one to be polite to Reddit's servers. The whole thing takes around 60 to 90 seconds.

### What it actually collects

| Step | What it gets |
|---|---|
| 1 | The post itself: title, body text, author, timestamp, all comments |
| 2 | The posting account: when it was created, how much karma it has |
| 3 | The subreddit: description, whether it is a default Reddit community |
| 4 | The top 50 recent posts from that subreddit (used to measure whether this post fits the community's usual topics) |
| 5 | Crossposts, if any exist (other Reddit posts that shared the same content) |
| 6 | Comment histories for the first 3 people who engaged, to check whether they already knew each other before this post |

### One thing to know about karma

Reddit only tells us what an account's karma is right now, not what it was when the post was made. For recent posts this barely matters. For older posts the number might be higher than it was at the time. CASCADE flags this automatically in the data file so it is recorded.

### When automatic collection does not work

| What you see | Why it happened | What to do |
|---|---|---|
| Post not found (404) | Post was deleted, or the URL is wrong | Try the manual path below. Archived copies may exist on Arctic Shift |
| HTTP 403 Forbidden | The subreddit is private or quarantined | Cannot be collected automatically, use the manual path |
| Network error | No internet connection or a firewall is blocking it | Check your connection |
| Cannot parse URL | The URL format was not recognised | Make sure it is a full reddit.com/r/.../comments/.../ URL |

---

## Option B: Build the data file yourself

Use this path if the post was deleted, the subreddit is private, or you want complete control over what goes into the analysis.

### Tools that help

- **Reddit's own browser** - visit the post, click through the comments, check the user profiles
- **Reddit's public JSON** - add `.json` to any Reddit URL in your browser to get the raw data. For example: `https://www.reddit.com/r/worldnews/comments/abc123.json`
- **Old Reddit** - `old.reddit.com` shows more metadata on a single page
- **Arctic Shift** at `arctic-shift.quanticle.net` - good for deleted or archived posts
- **Pushshift** - for historical Reddit data (availability varies)

### What to look for and where to find it

| Field | Where to find it |
|---|---|
| Post ID | The random string in the URL after `/comments/`, for example `abc123` |
| Author | Shown on the post |
| Subreddit | The `r/...` part of the URL, without the `r/` |
| Post creation time | Hover over the post timestamp to get the exact time, then convert to UTC |
| Title | The post title |
| Body | The post body text. Use an empty string `""` for image or link posts |
| Account creation date | Click the author's username, go to their profile, look for the cake day or account age |
| Account karma | The author's total karma. Use whatever you can find. If you only have the current number, that is fine |
| Subreddit description | Found in the subreddit sidebar |
| Top 50 subreddit titles | The titles of the top 50 recent posts from that subreddit. These are used to measure whether the post fits the community |
| Comments | Each comment's author, timestamp, and whether it is still active or was deleted |
| Crossposts | Any other Reddit posts that shared the same content |
| Co-engagement graph | Whether the first 3 commenters have interacted before (see below) |

### The co-engagement graph: what it is and how to check it

The co-engagement graph captures whether the first 3 people to comment on the post had any prior relationship. This matters because coordinated networks of accounts often have a history together.

To build it manually:

1. Find the first 3 distinct commenters on the post (not the post author).
2. For each pair of those 3 people, go to their comment histories: `reddit.com/user/{username}/comments`
3. Look at their comments from the 90 days before the post was made.
4. If two of them both commented in the same thread during that window, they have a connection. Add an edge between them.
5. If two users have no shared threads in that window, there is no edge between them.

If you cannot check this (for example, because the accounts are deleted), just use an empty edges list. CASCADE will record a sentinel value of 999.0 for that feature, which actually carries its own meaning: disconnected or unverifiable engagers is itself a signal the system understands.

---

## The full data file format

This is what `propagation.json` looks like with every field explained. Fields that say REQUIRED will cause an error if they are missing.

```json
{
  "schema_version": "1.0",
  "post_id": "abc123",
  "author": "u/username",
  "subreddit": "worldnews",
  "created_utc": "2024-11-16T08:54:08Z",
  "title": "Breaking: something happened",
  "body": "",
  "temporal_completeness": true,

  "account": {
    "created_utc": "2023-01-01T00:00:00Z",
    "karma_at_post": 1847
  },

  "subreddit_meta": {
    "is_default": false,
    "description": "The subreddit sidebar text goes here",
    "frozen_top50_titles": [
      "First top post title",
      "Second top post title"
    ]
  },

  "comments": [
    {
      "id": "comment_id",
      "author": "u/commenter",
      "created_utc": "2024-11-16T09:00:00Z",
      "status": "active"
    }
  ],

  "crossposts": [
    {
      "id": "crosspost_id",
      "author": "u/reposter",
      "subreddit": "politics",
      "created_utc": "2024-11-16T11:30:00Z",
      "is_bot": false
    }
  ],

  "co_engagement_graph": {
    "nodes": ["u/user1", "u/user2", "u/user3"],
    "edges": [
      ["u/user1", "u/user2"]
    ]
  }
}
```

A few notes on specific fields:

- `temporal_completeness`: set to `true` if you believe you have all the comments and crossposts. Set to `false` if the post was popular and you only captured a portion.
- `status` on comments: use `"active"` for visible comments, `"deleted"` for user-deleted ones, `"removed"` for moderator-removed ones.
- `is_bot` on crossposts: set to `true` for known bot accounts like AutoCrosspostBot. CASCADE ignores bot crossposts when calculating how fast the content spread.
- All timestamps must be in UTC and end with a `Z`. Example: `"2024-11-16T08:54:08Z"`. Any other format will cause a parsing error.

### Special values CASCADE understands

Some features produce special numbers instead of a real measurement. These are not errors, they mean something specific:

| Feature | Special value | What it means |
|---|---|---|
| F3 (does this post fit the subreddit) | -1.0 | The post is in a default Reddit community where topic coherence cannot be meaningfully measured |
| F4 (how fast did it spread) | 604800.0 | No crosspost was seen within 7 days. The content did not spread, or it spread outside Reddit |
| F6 (did the first engagers know each other) | 999.0 | Fewer than 3 distinct engagers, or the first 3 have no prior connection on record |

CASCADE handles all of these automatically. You do not need to enter them manually.

---

## The smallest possible file that will run

If you want to get started with minimal data and fill in more later, this is the bare minimum that will run through CASCADE without errors. Features with missing data will be scored at the median:

```json
{
  "schema_version": "1.0",
  "post_id": "abc123",
  "author": "u/username",
  "subreddit": "worldnews",
  "created_utc": "2024-11-16T08:54:08Z",
  "title": "Breaking: something happened",
  "body": "",
  "temporal_completeness": true,
  "account": {
    "created_utc": "2023-01-01T00:00:00Z",
    "karma_at_post": 1847
  },
  "subreddit_meta": {
    "is_default": false,
    "description": "",
    "frozen_top50_titles": []
  },
  "comments": [],
  "crossposts": [],
  "co_engagement_graph": { "nodes": [], "edges": [] }
}
```

Save this as `cases/MY-CASE/input/propagation.json`, put your image at `cases/MY-CASE/input/media.png`, then run:

```
cascade analyse --case MY-CASE --seed 42
```

---

## A few things that catch people out

**Private subreddits.** If the subreddit is private, `cascade collect` will fail with a 403 error. You cannot collect from private subreddits automatically. If you have access, use the manual path above.

**Deleted posts.** If the post was deleted, Reddit returns `[deleted]` for the author and an empty body. Arctic Shift may have an archived copy of the original content.

**Old posts.** For posts more than a few months old, the top 50 subreddit titles ideally should reflect what the subreddit looked like at the time of posting, not today. If you are doing a retroactive analysis and care about the accuracy of the topic coherence feature, look for historical data on Arctic Shift.

**Bot crossposts.** Known crosspost bots are listed in `config/known_crosspost_bots.json` and are automatically excluded from the spread timing calculation. If you are entering data manually, mark `"is_bot": true` for any bot accounts you recognise.

---

*For general usage, see the [README](../README.md). For chain-of-custody details, see [FORENSICS.md](FORENSICS.md).*
